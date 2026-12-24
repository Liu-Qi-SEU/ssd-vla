"""Two visible targets, ordinary gripper contacts, and real free-lid/slider motion."""
from pathlib import Path
import itertools
import json
import xml.etree.ElementTree as ET
import numpy as np
import transforms3d as t3d
import sapien.core as sapien
from envs.utils import ArmTag
from envs.utils.actor_utils import Actor, ArticulationActor
from custom_tasks.new_tasks_generation.base import TaskBase


class task8_open_bin_drawer(TaskBase):
    def load_actors(self):
        cfg=self.scene_config;root=Path(cfg['asset_root'])
        self.asset=json.loads((root/'provenance.json').read_text())
        rng=np.random.RandomState(self.scene_seed)
        positions={}
        for side in ('left','right'):
            sign=-1 if side=='left' else 1
            positions[side]=dict(x=cfg['center_x']+sign*cfg['unit_x']+rng.uniform(-cfg['position_jitter'],cfg['position_jitter']),
                dy=rng.uniform(-cfg['position_jitter'],cfg['position_jitter']),
                yaw=np.deg2rad(rng.uniform(-cfg['yaw_jitter_degrees'],cfg['yaw_jitter_degrees'])))
        bin_side='left' if self.spec['bin_left'] else 'right'
        drawer_side='right' if self.spec['bin_left'] else 'left'
        bpos=positions[bin_side];dpos=positions[drawer_side]
        self.bin_pose=sapien.Pose([bpos['x'],cfg['bin_y']+bpos['dy'],.74],
            t3d.quaternions.axangle2quat([0,0,1],bpos['yaw']))
        material=self.scene.create_physical_material(1.,.8,.01)
        for name,static in (('body',True),('lid',False)):
            builder=self.scene.create_actor_builder()
            if static:builder.set_physx_body_type('static')
            for rel in self.asset[name+'_collisions']:
                builder.add_convex_collision_from_file(filename=str(root/rel),material=material)
            builder.add_visual_from_file(filename=str(root/self.asset[name+'_visual']))
            entity=builder.build(name='task8_bin_'+name)
            pose=self.bin_pose
            if name=='lid':pose=sapien.Pose(self.bin_pose.p+[0,0,.0005],self.bin_pose.q)
            entity.set_pose(pose)
            for component in entity.get_components():
                if isinstance(component,(sapien.physx.PhysxRigidDynamicComponent,sapien.physx.PhysxRigidStaticComponent)):
                    for shape in component.collision_shapes:
                        shape.set_contact_offset(.0005);shape.set_rest_offset(0.)
            if name=='body':self.bin_body=entity
            else:
                contact=np.eye(4)
                # Wrist stays on the outer side of the bin; the final approach
                # moves vertically down from above, keeping the front view clear.
                yaw=0. if bin_side=='left' else np.pi
                rot=t3d.euler.euler2mat(0,np.deg2rad(cfg['lid_grasp_pitch_degrees']),yaw)
                convert=np.array([[0,0,1],[-1,0,0],[0,-1,0.]])
                contact[:3,:3]=rot@convert.T
                contact[:3,3]=self.asset['knob_contact_local_m']
                self.lid=Actor(entity,dict(scale=1.,contact_points_pose=[contact.tolist()]),mass=cfg['lid_mass_kg'])
        loader=self.scene.create_urdf_loader();loader.fix_root_link=True
        loader.scale=cfg['drawer_scale']
        entity=loader.load(str(root/'drawer/red.urdf'))
        entity.set_name('task8_drawer_unit')
        entity.set_pose(sapien.Pose([dpos['x'],cfg['drawer_y']+dpos['dy'],cfg['drawer_root_z']],
            t3d.quaternions.axangle2quat([0,0,1],dpos['yaw'])))
        z=cfg['drawer_root_z']
        if z>.7401:
            self.box('task8_drawer_plinth',[dpos['x'],cfg['drawer_y']+dpos['dy'],(.74+z)/2],
                     [.114,.109,(z-.74)/2],[.72,.64,.50,1.])
        for link in entity.get_links():
            for shape in link.get_collision_shapes():
                shape.set_contact_offset(.001);shape.set_rest_offset(0.)
        rot=t3d.euler.euler2mat(0,.3,np.pi/2)
        convert=np.array([[0,0,1],[-1,0,0],[0,-1,0.]])
        contact=np.eye(4);contact[:3,:3]=rot@convert.T;contact[:3,3]=[0,-.222,.077]
        self.drawer=ArticulationActor(entity,dict(scale=cfg['drawer_scale'],contact_points=[dict(base='drawer',matrix=contact.tolist())]),mass=.15)
        self.drawer.set_qpos(np.zeros(1))
        self.drawer_joint_limits=entity.get_active_joints()[0].get_limits().tolist()
        assert np.isclose(self.drawer_joint_limits[0][1],.145*cfg['drawer_scale'],atol=1e-6)
        for joint in entity.get_active_joints():
            joint.set_drive_properties(stiffness=0.,damping=3.);joint.set_friction(.1)
        actor=self.lid if self.spec['target']=='bin' else self.drawer
        self.execution_arm,self.nearest_distances=self.nearest_arm(actor.get_contact_point(0)[:3])
        assert self.execution_arm==self.spec['expected_arm']
        self.target_actor=actor
        self.max_lid_motion=0.;self.max_drawer_opening=0.;self.bilateral_contact=False
        self.finger_contacts=[];self.ever_target_contact=False
        self.add_prohibit_area(self.drawer,padding=.015)

    def scene_record(self):
        r=self.base_record()
        r.update(target=self.spec['target'],bin_left=self.spec['bin_left'],
            lid=dict(position=self.lid.get_pose().p.tolist(),quaternion=self.lid.get_pose().q.tolist()),
            drawer=dict(position=self.drawer.get_pose().p.tolist(),quaternion=self.drawer.get_pose().q.tolist(),qpos=self.drawer.get_qpos().tolist(),scale=self.scene_config['drawer_scale']),
            bin_body=dict(position=self.bin_body.get_pose().p.tolist(),quaternion=self.bin_body.get_pose().q.tolist()))
        return r

    def verify_framing(self):
        points=[]
        bounds=[([-.073,-.064,0],[.073,.064,.191],self.bin_pose)]
        # Exact URDF part bounds avoid treating the long, low handle as a
        # full-height solid box. Test actual housing/handle geometry instead.
        urdf=ET.parse(Path(self.scene_config['asset_root'])/'drawer/red.urdf')
        for visual in urdf.findall('.//visual'):
            box=visual.find('geometry/box')
            if box is None:continue
            center=np.fromstring(visual.find('origin').get('xyz'),sep=' ')
            half=np.fromstring(box.get('size'),sep=' ')/2
            scale=self.scene_config['drawer_scale']
            bounds.append(((center-half)*scale,(center+half)*scale,self.drawer.get_pose()))
        for lo,hi,pose in bounds:
            local=np.array(list(itertools.product(*zip(lo,hi))))
            points.extend(local@t3d.quaternions.quat2mat(pose.q).T+pose.p)
        camera=self.cameras.get_config()['head_camera']
        xyz=(np.asarray(camera['extrinsic_cv'])@np.c_[points,np.ones(len(points))].T).T[:,:3]
        uv=(np.asarray(camera['intrinsic_cv'])@xyz.T).T;uv=uv[:,:2]/uv[:,2:3]
        lo,hi=uv.min(0),uv.max(0)
        native=dict(zip(self.cameras.static_camera_name,self.cameras.static_camera_list))['head_camera']
        assert (xyz[:,2]>0).all() and (lo>[6,6]).all() and (hi<[native.width-6,native.height-6]).all(), f'Native camera crops Task8: {lo}, {hi}'
        return dict(verified=True,pixel_bounds=[lo.tolist(),hi.tolist()],view='head_camera',both_targets=True)

    def play_once(self):
        self.lid_initial=self.lid.get_pose().p.copy()
        self.lid_initial_rotation=t3d.quaternions.quat2mat(self.lid.get_pose().q)
        self.max_lid_motion=0.;self.max_drawer_opening=0.;self.ever_target_contact=False
        self.begin_policy();arm=ArmTag(self.execution_arm)
        if self.spec['target']=='bin':
            self.outer_top_grasp(arm)
            self.move(self.move_by_displacement(arm,z=self.scene_config['lid_lift_distance']))
        else:
            self.fixed_grasp(self.target_actor,arm,pre=.045)
            yaw=t3d.euler.quat2euler(self.drawer.get_pose().q)[2]
            distance=self.scene_config['pull_distance']
            self.move(self.move_by_displacement(arm,x=np.sin(yaw)*distance,y=-np.cos(yaw)*distance))
            self.move(self.open_gripper(arm))
            self.move(self.move_by_displacement(arm,y=-.035,z=.035))
        self.settle(self.scene_config['settle_steps']);self.snapshot('final')
        self.info['info']=dict(instruction=self.instruction,execution_arm=self.execution_arm)
        self.info['outcome']=self.outcome()
        return self.info

    def outer_top_grasp(self,arm):
        contact=self.lid.get_contact_point(0,'matrix')
        convert=np.array([[0,0,1],[-1,0,0],[0,-1,0.]])
        rot=contact[:3,:3]@convert
        quat=t3d.quaternions.mat2quat(rot).tolist()
        center=contact[:3,3]
        grasp=center-.12*rot[:,0]
        above=grasp+[0,0,self.scene_config['lid_overhead_clearance']]
        outer=above.copy();side=-1 if self.execution_arm=='left' else 1
        outer[0]=center[0]+side*self.scene_config['lid_outer_approach_offset']
        outer[1]=center[1]-self.scene_config['lid_outer_approach_front_clearance']
        approach=self.scene_config.get('lid_approach_protocol','legacy_outer_top_v1')
        if approach != 'legacy_outer_top_v1':
            from custom_tasks.task8_open_bin_drawer.trajectory import INWARD_PROTOCOL,inward_outer_x
            if approach != INWARD_PROTOCOL:raise ValueError(f'Unknown approach protocol: {approach}')
            start_x=float(self.get_arm_pose(self.execution_arm)[0])
            outer[0]=inward_outer_x(start_x,float(grasp[0]),float(outer[0]),self.execution_arm,
                self.scene_config['lid_minimum_inward_approach_m'])
            self.inward_tcp_x=[start_x]
            self.record_inward_tcp=True
        self.grasp_waypoints=[]
        for label,point in [('outer_approach',outer),('above_lid',above),('descend_to_knob',grasp)]:
            pose=point.tolist()+quat
            self.grasp_waypoints.append(dict(phase=label,ee_pose=pose))
            self.accurate_move(arm,pose)
            if not self.plan_success:raise RuntimeError(f'Outer/top bin grasp failed at {label}')
            self.snapshot(label)
        self.move(self.close_gripper(arm));self.snapshot('grasp')
        if approach != 'legacy_outer_top_v1':
            self.record_inward_tcp=False
            from custom_tasks.task8_open_bin_drawer.trajectory import verify_inward_path
            self.inward_trajectory_verification=verify_inward_path(self.inward_tcp_x,
                self.execution_arm,self.scene_config['lid_maximum_tcp_backtrack_m'])

    def contact_state(self):
        prefix='fl_' if self.execution_arm=='left' else 'fr_'
        expected={prefix+'link7',prefix+'link8'}
        touched=set()
        target='task8_bin_lid' if self.spec['target']=='bin' else 'drawer'
        for contact in self.scene.get_contacts():
            names={b.entity.name for b in contact.bodies}
            if target not in names:continue
            if not any(np.linalg.norm(p.impulse)>1e-8 for p in contact.points):continue
            touched.update(names&expected)
        return sorted(touched),len(touched)==2

    def record_events(self):
        self.record_inactive()
        if getattr(self,'record_inward_tcp',False):
            self.inward_tcp_x.append(float(self.get_arm_pose(self.execution_arm)[0]))
        self.max_lid_motion=max(self.max_lid_motion,float(np.linalg.norm(self.lid.get_pose().p-self.lid_initial)))
        opening=float(self.drawer.get_qpos()[0])
        self.max_drawer_opening=max(self.max_drawer_opening,abs(opening))
        self.finger_contacts,self.bilateral_contact=self.contact_state()
        self.ever_target_contact|=bool(self.finger_contacts)
        cfg=self.scene_config
        if self.spec['target']=='bin':
            height=float(self.lid.get_pose().p[2]-self.lid_initial[2])
            tilt=float(np.rad2deg(np.arccos(np.clip(t3d.quaternions.quat2mat(self.lid.get_pose().q)[2,2],-1,1))))
            good=(height>=cfg['minimum_lid_lift'] and tilt<=cfg['maximum_lid_tilt_degrees']
                  and self.bilateral_contact and self.max_drawer_opening<cfg['maximum_non_target_drawer_opening'])
        else:
            ee=np.asarray(self.get_arm_pose(self.execution_arm)[:3])
            handle=np.asarray(self.drawer.get_contact_point(0)[:3])
            good=(opening>=cfg['minimum_drawer_opening'] and self.active_open() and np.linalg.norm(ee-handle)>.13
                  and self.max_lid_motion<cfg['maximum_non_target_lid_displacement'] and self.ever_target_contact)
        good=good and self.inactive_max_motion<=cfg['maximum_inactive_tcp_displacement']
        self.stable_count=self.stable_count+1 if good else 0

    def outcome(self):
        return dict(success=bool(self.stable_count>=self.scene_config['stable_physics_steps']),
            target=self.spec['target'],execution_arm=self.execution_arm,
            lid_lift_m=float(self.lid.get_pose().p[2]-self.lid_initial[2]),
            drawer_opening_m=float(self.drawer.get_qpos()[0]),
            max_lid_displacement_m=self.max_lid_motion,max_drawer_opening_m=self.max_drawer_opening,
            finger_contacts=self.finger_contacts,bilateral_contact=self.bilateral_contact,
            ever_target_contact=self.ever_target_contact,stable_physics_steps=self.stable_count,
            inactive_tcp_max_displacement_m=self.inactive_max_motion)
