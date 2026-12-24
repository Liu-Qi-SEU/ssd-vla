"""Two real prismatic drawers: explicit color training, relational test."""
from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import transforms3d as t3d
import sapien.core as sapien
from envs.utils import ArmTag,create_actor
from envs.utils.actor_utils import ArticulationActor
from custom_tasks.task7_drawer_relation.asset import prepare_asset
from custom_tasks.new_tasks_generation.base import TaskBase,COLORS

class task7_drawer_relation(TaskBase):
    def load_actors(self):
        cfg=self.scene_config;rng=np.random.RandomState(self.scene_seed)
        self.drawers={};self.markers={};self.marker_initial={};self.marker_max_motion=0.
        for side in (0,1):
            x=(-1 if side==0 else 1)*cfg['unit_x']+rng.uniform(-cfg['position_jitter'],cfg['position_jitter'])
            y=cfg['unit_y']+rng.uniform(-cfg['position_jitter'],cfg['position_jitter'])
            color='red' if (side==0)==self.spec['red_left'] else 'blue'
            asset_root=Path(cfg['asset_root']);prepare_asset(asset_root)
            loader=self.scene.create_urdf_loader();loader.fix_root_link=True
            entity=loader.load(str(asset_root/(color+'.urdf')))
            base_z=cfg['root_input_z']
            self.box('plinth_'+color,[x,y,(base_z+.74)/2],[.113,.108,(base_z-.74)/2],[.72,.64,.50,1.])
            entity.set_name('drawer_unit_'+color);entity.set_pose(sapien.Pose([x,y,base_z]))
            for link in entity.get_links():
                for shape in link.get_collision_shapes():shape.set_contact_offset(.001);shape.set_rest_offset(0.)
            # A broad pull knob gives both fingers physical contact, with
            # clearance behind it for the wrist camera.
            ee_r=t3d.euler.euler2mat(0,.3,np.pi/2)
            convert=np.array([[0,0,1],[-1,0,0],[0,-1,0]],dtype=float)
            contact=np.eye(4);contact[:3,:3]=ee_r@convert.T;contact[:3,3]=[0,-.222,.077]
            a=ArticulationActor(entity,dict(scale=1.,contact_points=[dict(base='drawer',matrix=contact.tolist())]),mass=.15)
            a.set_qpos(np.zeros(1))
            for j in entity.get_active_joints():j.set_drive_properties(stiffness=0.,damping=3.);j.set_friction(.1)
            self.drawers[color]=a
            if cfg.get('include_markers', True):
                marker='cup' if (side==0)==self.spec['cup_left'] else 'bowl'
                z=base_z+.155+.002
                cat,idx=('021_cup',0) if marker=='cup' else ('002_bowl',5)
                obj=create_actor(self,sapien.Pose([x,y,z],[.5,.5,.5,.5]),cat,model_id=idx,convex=True,is_static=False)
                obj.set_name('marker_'+marker);self.markers[marker]=obj
            self.add_prohibit_area(a,padding=.015)
        target=self.drawers[self.spec['target']]
        contact=target.get_contact_point(0)
        self.execution_arm,self.nearest_distances=self.nearest_arm(contact[:3])
        self.target_color=self.spec['target'];self.other_color='blue' if self.target_color=='red' else 'red'

    def scene_record(self):
        r=self.base_record()
        r.update(drawers={n:dict(position=a.get_pose().p.tolist(),quaternion=a.get_pose().q.tolist(),qpos=a.get_qpos().tolist(),handle=a.get_contact_point(0)) for n,a in self.drawers.items()},
            markers={n:dict(position=a.get_pose().p.tolist(),quaternion=a.get_pose().q.tolist()) for n,a in self.markers.items()},
            red_left=self.spec['red_left'],cup_left=self.spec['cup_left'],target=self.target_color)
        return r

    def play_once(self):
        self.marker_initial={n:a.get_pose().p.copy() for n,a in self.markers.items()}
        self.begin_policy();arm=ArmTag(self.execution_arm)
        self.fixed_grasp(self.drawers[self.target_color],arm,pre=.04)
        contacts=[]
        for c in self.scene.get_contacts():
            names=[b.entity.name for b in c.bodies]
            if 'drawer' in names and any(n.startswith(('fl_','fr_')) or 'camera' in n for n in names):
                contacts.append(dict(bodies=names,impulse=sum(float(np.linalg.norm(p.impulse)) for p in c.points)))
        print('GRASP',json.dumps(dict(tcp=(self.robot.get_left_tcp_pose() if arm=='left' else self.robot.get_right_tcp_pose()),handle=self.drawers[self.target_color].get_contact_point(0),contacts=contacts)),flush=True)

        for _ in range(4):self.move(self.move_by_displacement(arm,y=-self.scene_config['pull_distance']/4))
        self.move(self.open_gripper(arm))
        self.move(self.move_by_displacement(arm,y=-.035,z=.035))
        self.settle(self.scene_config['settle_steps']);self.snapshot('final')
        self.info['info']=dict(instruction=self.instruction,execution_arm=self.execution_arm)
        self.info['outcome']=self.outcome();return self.info

    def record_events(self):
        self.record_inactive()
        for n,a in self.markers.items():
            self.marker_max_motion=max(self.marker_max_motion,float(np.linalg.norm(a.get_pose().p-self.marker_initial[n])))
        target=float(self.drawers[self.target_color].get_qpos()[0]);other=float(self.drawers[self.other_color].get_qpos()[0])
        good=target>=self.scene_config['minimum_opening'] and abs(other)<.006 and self.active_open() and self.marker_max_motion<.012
        self.stable_count=self.stable_count+1 if good else 0

    def outcome(self):
        q={n:a.get_qpos().tolist() for n,a in self.drawers.items()}
        opened=float(q[self.target_color][0]);other=float(q[self.other_color][0])
        ee=np.array(self.get_arm_pose(self.execution_arm)[:3]);handle=np.array(self.drawers[self.target_color].get_contact_point(0)[:3])
        withdrawn=bool(np.linalg.norm(ee-handle)>.13)
        return dict(success=bool(opened>=self.scene_config['minimum_opening'] and abs(other)<.006 and self.active_open() and self.marker_max_motion<.012 and self.stable_count>=125 and withdrawn),
            execution_arm=self.execution_arm,nearest_arm_distances=self.nearest_distances,
            opening_m=opened,non_target_opening_m=other,qpos=q,marker_max_motion=self.marker_max_motion,
            released=self.active_open(),withdrawn=withdrawn,stable_steps=self.stable_count,
            inactive_ee_max_translation=self.inactive_max_motion)
