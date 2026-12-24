"""Real grasp/lift initialization, then record only the held stacking suffix."""
import ssd_paths as paths
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
import sapien.core as sapien
import transforms3d as t3d
from envs._base_task import Base_Task
from envs.utils import ArmTag
from envs.utils.actor_utils import Actor
from custom_tasks.task5_stack_spatial_composition_held.protocol import instruction

def layout_assignment(index, destination):
    assert destination in ("left", "right")
    return destination, destination == "left"


ASSETS=paths.ROBOTWIN / 'assets/objects'
UPRIGHT=t3d.euler.euler2quat(np.pi/2,0,0)

@lru_cache(maxsize=4)
def geometry(category, model):
    import trimesh
    root=ASSETS/category
    data=json.loads((root/f'model_data{model}.json').read_text())
    data.setdefault('scale', [1., 1., 1.])
    vertices=[]
    for kind in ('visual','collision'):
        m=trimesh.load(root/kind/f'base{model}.glb',force='mesh',process=False)
        vertices.append(np.asarray(m.vertices)*np.array(data['scale']))
    return data,np.concatenate(vertices)

class task5_stack_spatial_composition(Base_Task):
    def setup_demo(self, **kwargs):
        self.scene_config=deepcopy(kwargs['scene_config'])
        self.scene_seed=int(kwargs['seed']);self.layout_index=int(kwargs.pop('layout_index',0))
        self.target_category=kwargs.pop('target_category','bowl');self.destination=kwargs.pop('destination','left')
        self.execution_arm=self.destination
        self.expert_placement_goal=deepcopy(kwargs.pop('expert_placement_goal',None))
        self.expert_placement_quaternion=deepcopy(kwargs.pop('expert_placement_quaternion',None))
        self.tracking=False;self.grasp_lift_success=False;self.expert_grasp=None
        requested=bool(kwargs.get('save_data'));kwargs['save_data']=False
        super()._init_task_env_(**kwargs)
        self.record_suffix=requested;self.step_lim=600
        self.instruction=instruction(self.target_category,self.destination,self.execution_arm)
        self.table_initial=self.scene_record();self.handoff_scene=None
        self.initial_poses={n:a.get_pose().to_transformation_matrix().copy() for n,a in self.objects.items()}
        self.previous_position=self.objects['source'].get_pose().p.copy();self.stable_count=0
        self.max_inactive_displacement=0.;self.max_base_displacement=0.;self.tracking=True
        native=self.scene.step;self._native_scene_step=native
        def observed():
            native()
            if self.tracking:self.record_events()
        self.scene.step=observed
        for side in ('left','right'):
            name=side+'_plan_path';original=getattr(self.robot,name)
            def checked(*a,_native=original,**kw):
                r=_native(*a,**kw)
                if r.get('status')=='Success':
                    travel=np.abs(np.diff(np.asarray(r['position']),axis=0)).sum(axis=0)
                    if travel.max()>self.scene_config['expert_motion_quality']['max_segment_joint_travel_radians']:
                        raise RuntimeError('Expert motion quality rejected: joint travel exceeds pi')
                return r
            setattr(self.robot,name,checked)

    def add_asset(self, kind, xy, support_z, name, static=False, width=None):
        spec=self.scene_config['assets'][kind];root=ASSETS/spec['category'];model=spec['model_id']
        data,vertices=geometry(spec['category'],model);data=deepcopy(data)
        scale=np.array(data['scale'])
        if width is not None:
            factor=width/np.ptp(vertices,axis=0)[0];scale*=factor;vertices=vertices*factor
        data['scale']=scale.tolist()
        world=vertices@t3d.quaternions.quat2mat(UPRIGHT).T
        origin=support_z-world[:,2].min()+.0005
        builder=self.scene.create_actor_builder();builder.set_physx_body_type('static' if static else 'dynamic')
        builder.add_multiple_convex_collisions_from_file(filename=str(root/'collision'/f'base{model}.glb'),scale=scale.tolist())
        builder.add_visual_from_file(filename=str(root/'visual'/f'base{model}.glb'),scale=scale.tolist())
        entity=builder.build(name=name);entity.set_pose(sapien.Pose([*xy,origin],UPRIGHT))
        actor=Actor(entity,data,mass=.06 if kind=='bowl' else .08)
        # The plate asset has no native grasp annotations. Local rim contacts
        # add only planner metadata; actual visual/collision meshes stay intact.
        if kind=='plate':
            points=[]
            for sign in (-1,1):
                m=np.eye(4)
                m[:3,3]=[sign*.103/scale[0],.0395/scale[1],0]
                points.append(m.tolist())
            actor.config['contact_points_pose']=points
        return actor,origin+world[:,2].max()

    def load_actors(self):
        c=self.scene_config;rng=np.random.RandomState(self.scene_seed)
        self.supports={};self.objects={}
        self.supports['board'],top=self.add_asset('board',c['source_xy'],c['table_height'],'source_board',True,c['board_width'])
        for name,key in [('left_target','left_target_xy'),('right_target','right_target_xy'),('source','source_xy')]:
            jitter=c['source_jitter'] if name=='source' else c['target_jitter']
            xy=np.array(c[key])+rng.uniform(-jitter,jitter,2)
            self.objects[name],_=self.add_asset(self.target_category,xy,top if name=='source' else c['table_height'],name)
            self.add_prohibit_area(self.objects[name],padding=.025)

    def scene_record(self):
        return dict(seed=self.scene_seed,target=self.target_category,layout_index=self.layout_index,execution_arm=self.execution_arm,
            objects={n:dict(position=a.get_pose().p.tolist(),quaternion=a.get_pose().q.tolist()) for n,a in self.objects.items()},
            supports={n:dict(position=a.get_pose().p.tolist(),quaternion=a.get_pose().q.tolist()) for n,a in self.supports.items()},
            left_ee=list(self.get_arm_pose('left')),right_ee=list(self.get_arm_pose('right')))

    def debug(self,stage):
        print('STAGE '+json.dumps(dict(stage=stage,plan=bool(self.plan_success),scene=self.scene_record())),flush=True)
        if getattr(self,'debug_directory',None):
            import imageio.v2 as imageio
            root=Path(self.debug_directory);root.mkdir(parents=True,exist_ok=True)
            for name,cam in self.get_obs()['observation'].items():
                if 'rgb' in cam:imageio.imwrite(root/f'{self.target_category}_{self.destination}_{stage}_{name}.png',cam['rgb'])

    def choose_best_pose(self,res_pose,center_pose,arm_tag=None):
        from envs.utils.transforms import rotate_along_axis
        sign=-1 if str(arm_tag)=='left' else 1
        candidates=[]
        for angle in (.3,.45,.6,.75,.9):
            pose=rotate_along_axis(res_pose,center_pose,[0,1,0],angle,axis_type='world',towards=[sign,0,0])
            for roll in (0.,np.pi):
                q=t3d.quaternions.qmult(pose[3:],t3d.euler.euler2quat(roll,0,0)).tolist()
                candidates.append(pose[:3]+q)
        planned=getattr(self.robot,str(arm_tag)+'_plan_multi_path')(candidates)
        choices=[]
        for i,p in enumerate(candidates):
            if planned['status'][i]!='Success':continue
            offset=np.array(p[:3])-np.array(center_pose[:3])
            if sign*offset[0]<.02 or offset[2]<.02:continue
            q=np.asarray(planned['position'][i]);travel=np.abs(np.diff(q,axis=0)).sum(axis=0)
            if travel.max()>np.pi:continue
            choices.append((float(travel.sum()+.25*abs(q[-1,5])),i))
        if not choices:raise RuntimeError('No legal same-side oblique grasp pose')
        cost,index=min(choices)
        print('EXPERT_GRASP '+json.dumps(dict(arm=str(arm_tag),pose=candidates[index],cost=cost)),flush=True)
        return candidates[index]

    def choose_grasp_pose(self,actor,arm_tag,pre_dis=.1,target_dis=0,contact_point_id=None):
        if self.target_category=='plate':
            # Pinch the rim on the executing arm's own side. Approach from
            # outside and above, so the wrist never enters from the front rim.
            side=str(arm_tag);sign=-1 if side=='left' else 1
            contact=actor.get_contact_point(0 if side=='left' else 1,'matrix')[:3,3]
            pose=actor.get_pose().to_transformation_matrix()
            up=pose[:3,1];outward=sign*pose[:3,0]
            candidates=[]
            for angle in (.45,.6,.75,.9,1.05):
                approach=-np.sin(angle)*outward-np.cos(angle)*up
                closing=np.cos(angle)*outward-np.sin(angle)*up
                rotation=np.column_stack((approach,closing,np.cross(approach,closing)))
                for roll in (0.,np.pi):
                    r=rotation@t3d.euler.euler2mat(roll,0,0)
                    q=t3d.quaternions.mat2quat(r).tolist()
                    pre=(contact-(.12+pre_dis)*approach).tolist()+q
                    grasp=(contact-(.12+target_dis)*approach).tolist()+q
                    candidates.append((pre,grasp,angle,roll))
            planner=getattr(self.robot,side+'_plan_multi_path')
            planned_pre=planner([c[0] for c in candidates])
            planned_grasp=planner([c[1] for c in candidates])
            choices=[]
            for i,(pre,grasp,angle,roll) in enumerate(candidates):
                if any(result['status'][i]!='Success' for result in (planned_pre,planned_grasp)):continue
                paths=[np.asarray(result['position'][i]) for result in (planned_pre,planned_grasp)]
                travel=[np.abs(np.diff(path,axis=0)).sum(axis=0) for path in paths]
                if any(q.max()>np.pi for q in travel):continue
                choices.append((float(sum(q.sum() for q in travel)),i))
            if not choices:raise RuntimeError('No legal same-side oblique grasp pose')
            cost,index=min(choices);pre,grasp,angle,roll=candidates[index]
            assert sign*(grasp[0]-pose[0,3])>.12 and abs(grasp[1]-pose[1,3])<.01
            self.expert_grasp=dict(strategy='same_side_oblique_rim',arm=side,contact=contact.tolist(),
                                  object_center=pose[:3,3].tolist(),pre=pre,grasp=grasp,angle=angle,roll=roll,cost=cost)
            print('EXPERT_PLATE_SIDE_GRASP '+json.dumps(self.expert_grasp),flush=True)
            return pre,grasp
        return super().choose_grasp_pose(actor,arm_tag,pre_dis,target_dis,contact_point_id)

    def prepare_handoff(self):
        arm=ArmTag(self.execution_arm);obj=self.objects['source'];self.save_data=False
        self.debug('initial')
        if self.save_data:self._update_render();self._take_picture()
        contact=(6 if self.execution_arm=='left' else 4) if self.target_category=='bowl' else (0 if self.execution_arm=='left' else 1)
        self.move(self.grasp_actor(obj,arm,contact_point_id=contact,pre_grasp_dis=.10))
        self.debug('grasp')
        self.move(self.move_by_displacement(arm,z=self.scene_config['lift_distance']))
        for _ in range(120):self.scene.step()
        if not self.plan_success:raise RuntimeError('Grasp initialization planning failed')
        if obj.get_pose().p[2]-self.table_initial['objects']['source']['position'][2]<.08:
            raise RuntimeError('Physical grasp did not lift target')
        start=obj.get_pose().p.copy()
        for _ in range(120):self.scene.step()
        self.max_grasp_drift=float(np.linalg.norm(obj.get_pose().p-start))
        if self.max_grasp_drift>.004:raise RuntimeError('Grasp unstable before handoff')
        self.grasp_lift_success=True;self.handoff_scene=self.scene_record()
        self.prefix_path_counts={a:self.left_cnt if a=='left' and not self.need_plan else self.right_cnt if a=='right' and not self.need_plan else len(getattr(self,a+'_joint_path')) for a in ('left','right')}
        self.save_data=self.record_suffix
        self.debug('held_start')
        if self.save_data:self._update_render();self._take_picture()
        return deepcopy(self.handoff_scene)

    def play_once(self):
        self.prepare_handoff();arm=ArmTag(self.execution_arm);obj=self.objects['source'];base=self.objects[self.destination+'_target']
        target=base.get_pose().p.copy()+[0,0,self.scene_config['stack_release_height'][self.target_category]]
        current=obj.get_pose().to_transformation_matrix();desired=self.initial_poses['source'][:3,:3]
        ee=np.array(self.get_arm_pose(self.execution_arm));choices=[]
        # A round bowl/plate has no required yaw. Search ordinary upright
        # placements and reject unreachable wrist branches before executing.
        for yaw in (0.,np.pi/4,-np.pi/4,np.pi/2,-np.pi/2,np.pi,3*np.pi/4,-3*np.pi/4):
            correction=t3d.euler.euler2mat(0,0,yaw)@desired@current[:3,:3].T
            q=t3d.quaternions.mat2quat(correction@t3d.quaternions.quat2mat(ee[3:]))
            offset=correction@(current[:3,3]-ee[:3]);high=target+[0,0,.045]
            poses=[(high-offset).tolist()+q.tolist(),(target-offset).tolist()+q.tolist()]
            if not self.need_plan:
                choices=[(0.,q,offset,high)];break
            result=getattr(self.robot,self.execution_arm+'_plan_multi_path')(poses+[ee.tolist()]*8)
            if all(result['status'][i]=='Success' for i in (0,1)):
                paths=[np.asarray(result['position'][i]) for i in (0,1)]
                if any(np.abs(np.diff(p,axis=0)).sum(axis=0).max()>np.pi for p in paths):continue
                cost=sum(np.abs(np.diff(p,axis=0)).sum() for p in paths)
                choices.append((float(cost),q,offset,high))
        if not choices:raise RuntimeError('Stacking placement failed')
        _,q,offset,high=min(choices,key=lambda c:c[0])
        self.expert_placement_goal=target.tolist();self.expert_placement_quaternion=q.tolist()
        self.move(self.move_to_pose(arm,(high-offset).tolist()+q.tolist()));self.debug('above_target')
        self.move(self.move_to_pose(arm,(target-offset).tolist()+q.tolist()));self.debug('lowered')
        self.move(self.open_gripper(arm))
        self.move(self.move_to_pose(arm,(high-offset).tolist()+q.tolist()))
        self.move(self.move_by_displacement(arm,y=-.10,z=.04))
        for i in range(self.scene_config['settle_steps']):
            self.scene.step()
            if self.save_data and i%self.save_freq==0:self._update_render();self._take_picture()
        self.debug('final')
        if self.save_data:self._update_render();self._take_picture()
        self.info['info']=dict(instruction=self.instruction,target=self.target_category,destination=self.destination,execution_arm=self.execution_arm)
        self.info['outcome']=self.outcome()
        return self.info

    def record_events(self):
        source=self.objects['source'];target=self.objects[self.destination+'_target'];other=self.objects[('right' if self.destination=='left' else 'left')+'_target']
        p,b=source.get_pose().p,target.get_pose().p
        self.max_inactive_displacement=max(self.max_inactive_displacement,float(np.linalg.norm(other.get_pose().p-self.initial_poses[('right' if self.destination=='left' else 'left')+'_target'][:3,3])))
        self.max_base_displacement=max(self.max_base_displacement,float(np.linalg.norm(b-self.initial_poses[self.destination+'_target'][:3,3])))
        self.support_contact=bool(self.check_actors_contact(source.get_name(),target.get_name()))
        self.xy_error=float(np.linalg.norm(p[:2]-b[:2]));self.height_delta=float(p[2]-b[2])
        self.upright_min=float(min(a.get_pose().to_transformation_matrix()[2,1] for a in (source,target)))
        displacement=float(np.linalg.norm(p-self.previous_position));self.previous_position=p.copy()
        open_=self.is_left_gripper_open() if self.execution_arm=='left' else self.is_right_gripper_open()
        good=(self.grasp_lift_success and open_ and self.support_contact and self.xy_error<self.scene_config['success_xy_tolerance'] and .004<self.height_delta<.08 and self.upright_min>.94 and displacement<.0002)
        self.stable_count=self.stable_count+1 if good else 0

    def outcome(self):
        open_=self.is_left_gripper_open() if self.execution_arm=='left' else self.is_right_gripper_open()
        return dict(success=bool(self.grasp_lift_success and open_ and self.stable_count>=self.scene_config['stable_steps'] and self.max_inactive_displacement<self.scene_config['inactive_object_tolerance'] and self.max_base_displacement<self.scene_config['target_displacement_tolerance']),
            grasp_lift_success=self.grasp_lift_success,released=bool(open_),stable_physics_steps=self.stable_count,
            correct_target_contact=getattr(self,'support_contact',False),xy_error_m=getattr(self,'xy_error',None),height_delta_m=getattr(self,'height_delta',None),
            upright_min=getattr(self,'upright_min',None),inactive_target_max_displacement_m=self.max_inactive_displacement,base_max_displacement_m=self.max_base_displacement,
            source_position=self.objects['source'].get_pose().p.tolist(),execution_arm=self.execution_arm)

    def check_success(self):
        return bool(self.tracking and self.outcome()['success'])

    def close_env(self,clear_cache=False):
        self.tracking=False
        if hasattr(self,'_native_scene_step'):
            self.scene.step=self._native_scene_step;del self._native_scene_step
        return super().close_env(clear_cache=clear_cache)
