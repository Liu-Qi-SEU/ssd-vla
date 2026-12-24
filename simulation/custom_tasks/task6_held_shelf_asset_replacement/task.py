"""Evaluation-only Shelf scene; inherit C6 grasp and stable-support scoring."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import sapien.core as sapien
import transforms3d as t3d
from envs._base_task import Base_Task
from envs.utils import create_actor
from envs.utils.actor_utils import Actor

from custom_tasks.task6_cup_bowl_destination_composition_v2.task import task6_cup_bowl_destination_composition_v2 as NativeTask
from custom_tasks.task6_held_plate_object_generalization.task import (
    task6_held_plate_object_generalization as PlateTask,geometry,ASSETS,ASSET_IDS)
from .protocol import instruction,verify_scene


class ShelfTask(PlateTask):
    def setup_demo(self,**kwargs):
        self.scene_config=deepcopy(kwargs['scene_config'])
        self.shelf_geometry=json.loads(Path(kwargs.pop('shelf_geometry')).read_text())
        self.scene_seed=int(kwargs['seed'])
        self.layout_index=int(kwargs.pop('layout_index',self.scene_seed%1000))
        self.execution_arm='left' if self.layout_index%2==0 else 'right'
        self.shelf_on_left=self.execution_arm=='left'
        self.target_category=kwargs.pop('target_category')
        self.destination=kwargs.pop('destination','shelf')
        assert self.target_category=='plate' and self.destination=='shelf'
        self.shared_grasp_prefix=deepcopy(kwargs.pop('shared_grasp_prefix',None))
        self.tracking=False;kwargs['save_data']=False
        Base_Task._init_task_env_(self,**kwargs)
        self.record_suffix=False
        self.instruction=instruction(self.target_category,'shelf',self.execution_arm)
        self.step_lim=600;self.table_initial=self.scene_record();self.handoff_scene=None
        self.max_distractor_translation=0.;self.support_contact=False;self.stable_count=0
        self.success_criterion='stable_support_v2';self.placement_stable_count=0
        self.max_support_robot_impulse=0.;self.max_grasp_drift=0.;self.release_ee_position=None
        self.previous_position=self.objects[self.target_category].get_pose().p.copy()
        self.robot_links={link.get_name() for entity in (self.robot.left_entity,self.robot.right_entity)
                           for link in entity.get_links()}
        self.enforce_expert_motion_quality=True
        plan_name=self.execution_arm+'_plan_path';native_plan=getattr(self.robot,plan_name)
        def checked_plan(*args,**kw):
            result=native_plan(*args,**kw)
            if self.enforce_expert_motion_quality and result.get('status')=='Success':
                path=np.asarray(result['position'])
                limit=self.scene_config['expert_motion_quality']['max_segment_joint_travel_radians']
                assert np.abs(np.diff(path,axis=0)).sum(axis=0).max()<=limit
            return result
        setattr(self.robot,plan_name,checked_plan)
        self._native_scene_step=self.scene.step
        def observed_step():
            self._native_scene_step()
            if self.tracking:self.record_events()
        self.scene.step=observed_step

    def load_actors(self):
        cfg=self.scene_config;rng=np.random.RandomState(self.scene_seed)
        self.supports={};self.objects={};self.goal_positions={}
        # Preserve C6's support draws and same-side destination assignment.
        for name in ('shelf','food_tray'):
            slot=int((name=='shelf')!=self.shelf_on_left)
            x=cfg['destination_x'][slot]+rng.uniform(-cfg['destination_jitter'],cfg['destination_jitter'])
            y=cfg['destination_y']+rng.uniform(-cfg['destination_jitter'],cfg['destination_jitter'])
            builder=self.scene.create_actor_builder();builder.set_physx_body_type('static')
            if name=='shelf':
                # Width grows from 38 to 48cm. Preserve the inner edge and
                # avoid static overlap with the opposite Food tray.
                x+=(-1 if self.shelf_on_left else 1)*cfg['shelf_outward_offset']
                for part in self.shelf_geometry['boxes']:
                    pose=sapien.Pose(part['center']);half=np.asarray(part['extents'])/2
                    material=self.renderer.create_material()
                    material.set_base_color(np.asarray(part['color'])/255.)
                    material.set_roughness(self.shelf_geometry['materials']['roughness'])
                    material.set_metallic(self.shelf_geometry['materials']['metallic'])
                    builder.add_box_collision(pose=pose,half_size=half)
                    builder.add_box_visual(pose=pose,half_size=half,material=material)
                entity=builder.build(name='destination_shelf')
                self.shelf_final_pose=[x,y,.740]
                # The lower board intersects some table-top plate grasp
                # preparations. It belongs to the held-state task, so place
                # this static fixture only after the real grasp is complete.
                entity.set_pose(sapien.Pose([x,y,-10.]))
                actor=Actor(entity,{'scale':[1.,1.,1.]})
                height=.740+self.shelf_geometry['upper_support_height']
                self.shelf_upper_world_z=height
            else:
                data,_,ymin,surface=geometry(name)
                category,model,_=ASSET_IDS[name];root=ASSETS/category
                builder.add_multiple_convex_collisions_from_file(filename=str(root/'collision'/f'base{model}.glb'),scale=data['scale'])
                builder.add_visual_from_file(filename=str(root/'visual'/f'base{model}.glb'),scale=data['scale'])
                entity=builder.build(name='destination_food_tray')
                entity.set_pose(sapien.Pose([x,y,.740-ymin],t3d.euler.euler2quat(np.pi/2,0,0)))
                actor=Actor(entity,deepcopy(data));height=.740-ymin+surface
            self.supports[name]=actor;self.goal_positions[name]=[x,y,height]
            self.add_prohibit_area(actor,padding=.025)
        names=('plate',) if self.target_category=='plate' else ('cup','bowl')
        for name in names:
            slot='source' if name==self.target_category else 'distractor'
            xy=np.array(cfg[slot+'_xy'])+rng.uniform(-cfg['source_jitter'],cfg['source_jitter'],2)
            if self.execution_arm=='left':xy[0]*=-1
            yaw=rng.uniform(-cfg['yaw_jitter'],cfg['yaw_jitter'])
            if name=='plate':
                q=t3d.quaternions.qmult(t3d.euler.euler2quat(0,0,yaw),t3d.euler.euler2quat(np.pi/2,0,0))
            else:
                yaw+=cfg['grasp_yaw_by_arm'][self.execution_arm]
                q=t3d.quaternions.qmult(t3d.euler.euler2quat(0,0,yaw),[.5,.5,.5,.5])
            if name!=self.target_category:continue
            category,model,_=ASSET_IDS[name]
            if name!='plate':
                actor=create_actor(self,pose=sapien.Pose([*xy,.741],q),modelname=category,model_id=model,convex=True)
            else:
                data,_,ymin,_=geometry(name);root=ASSETS/category
                builder=self.scene.create_actor_builder();builder.set_physx_body_type('dynamic')
                builder.add_multiple_convex_collisions_from_file(filename=str(root/'collision'/f'base{model}.glb'),scale=data['scale'])
                builder.add_visual_from_file(filename=str(root/'visual'/f'base{model}.glb'),scale=data['scale'])
                entity=builder.build(name='plate');entity.set_pose(sapien.Pose([*xy,.740-ymin+.0005],q))
                actor=Actor(entity,deepcopy(data),mass=.08)
                contacts=[]
                for sign in (-1,1):
                    matrix=np.eye(4);matrix[:3,3]=np.array([sign*.103,.0395,0.])/np.array(data['scale'])
                    contacts.append(matrix.tolist())
                actor.config['contact_points_pose']=contacts
            self.objects[name]=actor;self.add_prohibit_area(actor,padding=.04)

    def scene_record(self):
        return dict(seed=self.scene_seed,target=self.target_category,layout_index=self.layout_index,
                    execution_arm=self.execution_arm,shelf_on_left=self.shelf_on_left,
                    objects={n:dict(position=a.get_pose().p.tolist(),quaternion=a.get_pose().q.tolist()) for n,a in self.objects.items()},
                    supports={n:dict(position=a.get_pose().p.tolist(),quaternion=a.get_pose().q.tolist()) for n,a in self.supports.items()},
                    left_ee=list(self.get_arm_pose('left')),right_ee=list(self.get_arm_pose('right')))

    def prepare_handoff(self):
        method=PlateTask.prepare_handoff if self.target_category=='plate' else NativeTask.prepare_handoff
        method(self)
        self.tracking=False
        obj=self.objects[self.target_category];before=obj.get_pose().p.copy()
        self.supports['shelf'].actor.set_pose(sapien.Pose(self.shelf_final_pose))
        for _ in range(125):self.scene.step()
        drift=float(np.linalg.norm(obj.get_pose().p-before))
        assert drift<=.004,('Held object disturbed during static Shelf placement',drift)
        self.max_grasp_drift=max(self.max_grasp_drift,drift)
        self.previous_position=obj.get_pose().p.copy()
        self.handoff_scene=self.scene_record()
        self.placement_stable_count=0;self.stable_count=0;self.tracking=True
        verify_scene(self.handoff_scene)
        return deepcopy(self.handoff_scene)
