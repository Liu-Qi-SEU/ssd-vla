"""Physical Held cutlery: centered handoff, same-side placement, native cameras."""
import ssd_paths as paths
from pathlib import Path
from copy import deepcopy
import json
import numpy as np
import sapien.core as sapien
import transforms3d as t3d
from envs._base_task import Base_Task
from envs.utils import ArmTag
from envs.utils.actor_utils import Actor
from custom_tasks.task3_cutlery_composition_v2.protocol import instruction
from custom_tasks.task3_cutlery_composition_v2_preview.preview import material

ROOT=paths.OVERLAY / 'custom_tasks/task3_cutlery_composition_v2'


class Task3Held(Base_Task):
    def get_obs(self):
        obs=super().get_obs()
        channels=('head_camera','left_camera','right_camera')
        assert all(name in obs['observation'] for name in channels)
        obs['observation']={name:obs['observation'][name] for name in channels}
        return obs

    def setup_demo(self, **kwargs):
        for name in ('prepared_placement_rotation','placement_pinocchio','placement_geometry','preparation_path','preparation_lower_path'):
            if hasattr(self,name):delattr(self,name)
        self.scene_config=deepcopy(kwargs['scene_config'])
        self.replay_prepared_orientation=kwargs.pop('prepared_orientation_command',None)
        self.job=deepcopy(kwargs.pop('job'))
        self.execution_arm=self.job['arm'];self.sign=-1 if self.execution_arm=='left' else 1
        self.target_category=self.job['target'];self.destination=self.job['destination'];self.variant=self.job['variant']
        assert self.variant=='held' and self.job['target_side']==self.execution_arm
        self.record_requested=bool(kwargs.get('save_data',False));kwargs['save_data']=False
        self.tracking=False;self.held_for_placement=False;self.stable_count=0;self.max_support_robot_impulse=0.;self.table_contact=False
        super()._init_task_env_(**kwargs)
        pads=self.scene.create_physical_material(1.0,.8,0.)
        for entity in (self.robot.left_entity,self.robot.right_entity):
            entity.sleep_threshold=0.
            entity.solver_position_iterations=32;entity.solver_velocity_iterations=8
            for link in entity.get_links():
                if link.name in self.robot.gripper_name:
                    for shape in link.get_collision_shapes():shape.set_physical_material(pads)
        for joints in (self.robot.left_gripper,self.robot.right_gripper):
            for joint,_,_ in joints:joint.set_drive_property(stiffness=3000,damping=200)
        self.instruction=instruction(self.target_category,self.destination,self.variant,self.execution_arm)
        self.step_lim=800;self.source_initial=self.scene_record()
        self.previous_position=self.tool.get_pose().p.copy()
        self.robot_links={x.get_name() for x in self.robot.left_entity.get_links()}|{x.get_name() for x in self.robot.right_entity.get_links()}
        native=self.scene.step
        def step():
            native()
            if self.tracking:self.events()
        self.scene.step=step
        self.motion_checks=[]
        name=self.execution_arm+'_plan_path';original=getattr(self.robot,name)
        def checked(*a,**kw):
            result=original(*a,**kw)
            if result.get('status')=='Success':
                q=np.asarray(result['position']);d=np.diff(q,axis=0)
                travel=np.abs(d).sum(0)
                if travel.max()>np.pi:raise RuntimeError('Motion quality: segment joint travel exceeds pi')
                if len(d) and abs(d).max()>.12:raise RuntimeError('Motion quality: abrupt joint step')
                # Retiming only: same continuous joint path, half speed and
                # acceleration, improving stability of the narrow handles.
                if len(q)>1:
                    old=np.arange(len(q));new=np.linspace(0,len(q)-1,2*len(q)-1)
                    result['position']=np.column_stack([np.interp(new,old,q[:,i]) for i in range(q.shape[1])])
                    velocity=np.asarray(result['velocity'])
                    result['velocity']=np.column_stack([np.interp(new,old,velocity[:,i]) for i in range(velocity.shape[1])])*.5
            return result
        setattr(self.robot,name,checked)

    def load_actors(self):
        import trimesh
        cfg=self.scene_config;rng=np.random.RandomState(self.job['seed']);self.supports={};self.geometry={};self.support_centers={}
        for name,category,index in [('bowl','002_bowl',5),('holder','063_tabletrashbin',3)]:
            base=paths.ROBOTWIN / 'assets/objects'/category
            metadata=json.loads((base/f'model_data{index}.json').read_text())
            scale=np.asarray(metadata['scale'])*(1.7 if name=='bowl' else 1)
            rotation=t3d.euler.euler2mat(np.pi/2,0,0)
            mesh=trimesh.load(base/'collision'/f'base{index}.glb',force='mesh',process=False)
            v=(mesh.vertices*scale)@rotation.T
            shift=np.r_[-(v[:,:2].min(0)+v[:,:2].max(0))/2,-v[:,2].min()]
            local=sapien.Pose(shift,t3d.euler.euler2quat(np.pi/2,0,0))
            b=self.scene.create_actor_builder();b.set_physx_body_type('static')
            b.add_multiple_convex_collisions_from_file(filename=str(base/'collision'/f'base{index}.glb'),scale=scale.tolist(),pose=local)
            b.add_visual_from_file(filename=str(Path(cfg['asset_root'])/(name+'_two_tone.glb')),scale=scale.tolist(),pose=local)
            left=self.job['bowl_left'] if name=='bowl' else not self.job['bowl_left']
            xy=np.array([cfg.get('target_center_x',0.)+(-cfg['target_x'] if left else cfg['target_x']),cfg['target_y']])
            xy+=rng.uniform(-cfg.get('target_position_jitter',0.),cfg.get('target_position_jitter',0.),2)
            xy=xy.tolist()
            e=b.build(name='destination_'+name);e.set_pose(sapien.Pose([*xy,.740]))
            self.supports[name]=Actor(e,metadata);self.support_centers[name]=xy
            self.geometry[name]=dict(height=float(np.ptp(v[:,2])),radius=float(min(np.ptp(v[:,:2],axis=0))/2))
        self.asset=json.loads((Path(cfg['asset_root'])/'manifest.json').read_text())[self.target_category]
        self.tool_mesh=trimesh.load(self.asset['visual'],force='mesh',process=False)
        b=self.scene.create_actor_builder();friction=self.scene.create_physical_material(.8,.7,0.)
        for path in self.asset['collision']:b.add_convex_collision_from_file(filename=path,material=friction)
        b.add_visual_from_file(filename=self.asset['visual']);e=b.build(name='tool_'+self.target_category)
        self.fixtures=[]
        if self.variant=='held':
            xy=np.array([self.sign*.20,-.25])+rng.uniform(-.003,.003,2)
            for offset,half in [(-.025,[.045,.033,.04]),(.08,[.012,.033,.04])]:
                b=self.scene.create_actor_builder();b.set_physx_body_type('static')
                b.add_box_collision(half_size=half);b.add_box_visual(half_size=half,material=material(self.scene,[160,130,100]))
                rest=b.build(name='initialization_fixture_'+str(len(self.fixtures)))
                rest.set_pose(sapien.Pose([xy[0]+self.sign*offset,xy[1],.78]));self.fixtures.append(rest)
            rotation=t3d.euler.euler2mat(0,0,0 if self.sign==1 else np.pi)@t3d.euler.euler2mat(0,-np.pi/2,0)
            vertices=self.tool_mesh.vertices@rotation.T
            e.set_pose(sapien.Pose([*xy,.821-vertices[:,2].min()],t3d.quaternions.mat2quat(rotation)))
        else:
            source='bowl' if self.destination=='holder' else 'holder'
            xy=np.array(self.support_centers[source]);xy[0]+=self.sign*(.055 if source=='bowl' else .0);xy+=rng.uniform(-.003,.003,2);assert (xy[0]<0)==(self.execution_arm=='left')
            # Same real falling-and-settling construction as the accepted preview.
            tilt=np.deg2rad((35 if source=='bowl' else 8)+rng.uniform(-1.,1.))
            rotation=t3d.euler.euler2mat(0,0,-np.pi/2 if self.sign==1 else np.pi/2)@t3d.euler.euler2mat(tilt,0,np.pi)@t3d.euler.euler2mat(np.pi,0,0)
            v=self.tool_mesh.vertices@rotation.T
            z=.740+(.055 if source=='bowl' else .012)-v[:,2].min()
            e.set_pose(sapien.Pose([*xy,z],t3d.quaternions.mat2quat(rotation)))
        self.tool=Actor(e,{'scale':[1,1,1]},mass=self.asset['mass_kg'])

    def validate_source(self):
        if self.variant=='held':return {'required':False,'reason':'physical initialization fixture, removed before recording'}
        source='bowl' if self.destination=='holder' else 'holder';support=False;table=False
        for contact in self.scene.get_contacts():
            names={body.entity.name for body in contact.bodies}
            if self.tool.get_name() not in names:continue
            if sum(float(np.linalg.norm(p.impulse)) for p in contact.points)<1e-8:continue
            support|=self.supports[source].get_name() in names;table|='table' in names
        pose=self.tool.get_pose();v=self.tool_mesh.vertices@t3d.quaternions.quat2mat(pose.q).T+pose.p
        geometry=self.geometry[source];center=np.array(self.support_centers[source])
        inside=(v[:,2]<.740+geometry['height']-.012)&(np.linalg.norm(v[:,:2]-center,axis=1)<geometry['radius']*.85)
        result=dict(required=True,source=source,correct_support_contact=support,table_contact=table,inside_vertex_fraction=float(inside.mean()))
        if not support or table or inside.mean()<.1:raise RuntimeError('Invalid source support: '+json.dumps(result))
        return result

    def scene_record(self):
        return dict(execution_arm=self.execution_arm,variant=self.variant,objects={self.target_category:dict(position=self.tool.get_pose().p.tolist(),quaternion=self.tool.get_pose().q.tolist())},
                    supports={n:dict(position=a.get_pose().p.tolist(),quaternion=a.get_pose().q.tolist()) for n,a in self.supports.items()},
                    left_ee=list(self.get_arm_pose('left')),right_ee=list(self.get_arm_pose('right')))

    def snapshot(self,name):
        if not getattr(self,'debug_directory',None):return
        import imageio.v2 as imageio
        p=Path(self.debug_directory);p.mkdir(parents=True,exist_ok=True)
        imageio.imwrite(p/(name+'.png'),self.get_obs()['observation']['head_camera']['rgb'])
        record=self.scene_record()
        record['max_support_robot_impulse']=self.max_support_robot_impulse
        record['max_support_robot_contact']=getattr(self,'max_support_robot_contact',None)
        record['active_qpos']=getattr(self.robot,self.execution_arm+'_entity').get_qpos().tolist()
        record['drive_target']=[float(j.get_drive_target()[0]) for j in getattr(self.robot,self.execution_arm+'_arm_joints')]
        (p/(name+'.json')).write_text(json.dumps(record,indent=2))

    def pose_move(self,p,q):
        self.move(self.move_to_pose(ArmTag(self.execution_arm),list(p)+list(q)))
        if not self.plan_success:raise RuntimeError('Physical motion planning failed')

    def record_start(self):
        self.handoff_scene=self.scene_record();self.prefix_path_counts={a:(len(getattr(self,a+'_joint_path')) if self.need_plan else getattr(self,a+'_cnt')) for a in ('left','right')}
        self.save_data=self.record_requested;self.FRAME_IDX=0
        self.snapshot('initial_recorded')
        if self.save_data:self._update_render();self._take_picture()

    def grasp(self):
        pose=self.tool.get_pose();rotation=t3d.quaternions.quat2mat(pose.q)
        contact=pose.p+rotation@np.array([0.,0.,-.055 if self.variant=='held' else -.075])
        if self.variant=='held':
            q=t3d.quaternions.mat2quat(t3d.euler.euler2mat(0,0,0 if self.sign==1 else np.pi)@t3d.euler.euler2mat(0,np.pi/2,0))
        else:
            # Pinch across the handle width, approaching its broad face from
            # the exposed side. Pinching thickness can close below the pads.
            options=[];current_q=np.array(self.get_arm_pose(self.execution_arm)[3:])
            # Front-side approaches keep the wrist behind the rim and within
            # the six-joint arm workspace. Also test outer-side approaches.
            for pitch in [30,0,60,75]:
                for yaw in [0,30,-30,60,-60]:
                    az=np.pi/2+np.deg2rad(yaw);el=np.deg2rad(pitch)
                    approach=np.array([np.cos(az)*np.cos(el),np.sin(az)*np.cos(el),-np.sin(el)])
                    for closing_axis in [rotation[:,0],rotation[:,1]]:
                        closing=closing_axis-approach*np.dot(approach,closing_axis)
                        if np.linalg.norm(closing)<.2:continue
                        closing/=np.linalg.norm(closing)
                        width_alignment=abs(np.dot(closing,rotation[:,1]))
                        if self.target_category=='spoon' and width_alignment<.65:continue
                        for flip in [1,-1]:
                            c=closing*flip;trial=t3d.quaternions.mat2quat(np.column_stack([approach,c,np.cross(approach,c)]))
                            ep=contact-.12*approach
                            score=2*(1-abs(np.dot(trial,current_q)))+.03*abs(yaw)/30+.6*(1-width_alignment)
                            options.append((score,trial,ep,approach.copy()))
            options.sort(key=lambda x:x[0]);chosen=None
            planner=getattr(self.robot,self.execution_arm+'_plan_path');entity=getattr(self.robot,self.execution_arm+'_entity')
            indices=[entity.get_active_joints().index(j) for j in getattr(self.robot,self.execution_arm+'_arm_joints')]
            for _,trial,ep,approach in options:
                if not self.need_plan:chosen=trial;break
                current=entity.get_qpos().copy();paths=[]
                for point in [ep-.10*approach,ep,ep+[0,0,.20]]:
                    try:result=planner(list(point)+list(trial),last_qpos=current)
                    except RuntimeError as error:
                        print('GRASP_PATH_REJECT '+str(error),flush=True);break
                    if result.get('status')!='Success':break
                    paths.append(result);current[indices]=result['position'][-1]
                if len(paths)==3:chosen=trial;self.grasp_paths=paths;break
            if chosen is None:raise RuntimeError('No reachable side grasp with smooth lift')
            q=chosen
            print('GRASP_CHOICE '+json.dumps(dict(contact=contact.tolist(),q=q.tolist())),flush=True)
        approach=t3d.quaternions.quat2mat(q)[:,0];ee=contact-.12*approach
        name=self.execution_arm+'_plan_path';original=getattr(self.robot,name)
        if self.variant=='full' and self.need_plan:
            cached=list(self.grasp_paths);setattr(self.robot,name,lambda *a,**kw:cached.pop(0))
        try:
            self.pose_move(ee-.10*approach,q);self.pose_move(ee,q)
            self.move(self.close_gripper(ArmTag(self.execution_arm)))
            for _ in range(100):self.scene.step()
            self.snapshot('grasp_closed')
            before=self.tool.get_pose().p.copy()
            self.move(self.move_by_displacement(ArmTag(self.execution_arm),z=.20))
        finally:setattr(self.robot,name,original)
        self.snapshot('after_lift')
        if not self.plan_success or self.tool.get_pose().p[2]-before[2]<.12:raise RuntimeError('Physical grasp did not lift target')
        for f in self.fixtures:self.scene.remove_entity(f)
        self.fixtures=[]
        ee_pose=sapien.Pose(self.get_arm_pose(self.execution_arm)[:3],self.get_arm_pose(self.execution_arm)[3:])
        self.ee_to_tool=np.linalg.inv(ee_pose.to_transformation_matrix())@self.tool.get_pose().to_transformation_matrix()

        if self.scene_config.get('placement_prepare_orientation_before_recording'):
            # Held starts ready for placement. Orient the real grasp during
            # initialization, then keep that orientation through the demonstration.
            if self.replay_prepared_orientation is None:
                self.choosing_preparation=True
                try:_,ready_q=self.placement_pose()
                finally:self.choosing_preparation=False
            else:ready_q=np.asarray(self.replay_prepared_orientation)
            self.prepared_orientation_command=np.asarray(ready_q).tolist()
            ready_p=self.ready_tool_position(ready_q)
            original=getattr(self.robot,name)
            if self.need_plan and hasattr(self,'preparation_path'):
                setattr(self.robot,name,lambda *a,**kw:self.preparation_path)
            high=ready_p.copy();high[2]=max(high[2],self.scene_config.get('placement_preparation_tool_height',high[2]))
            try:self.move_tool(high,ready_q)
            finally:setattr(self.robot,name,original)
            before=self.tool.get_pose().p.copy()
            for _ in range(150):self.scene.step()
            if np.linalg.norm(self.tool.get_pose().p-before)>.004:
                raise RuntimeError('Prepared side grasp unstable')
            # Rotation during physical preparation can alter the narrow-handle
            # pinch. Re-measure its real transform and correct to the same saved
            # upright command before the learning trajectory starts. Replay uses
            # the identical extra native path and command, never a tool teleport.
            ee_pose=sapien.Pose(self.get_arm_pose(self.execution_arm)[:3],self.get_arm_pose(self.execution_arm)[3:])
            self.ee_to_tool=np.linalg.inv(ee_pose.to_transformation_matrix())@self.tool.get_pose().to_transformation_matrix()
            original_lower=getattr(self.robot,name)
            if self.need_plan and hasattr(self,'preparation_lower_path'):
                setattr(self.robot,name,lambda *a,**kw:self.preparation_lower_path)
            try:self.move_tool(ready_p,ready_q)
            finally:setattr(self.robot,name,original_lower)
            for _ in range(150):self.scene.step()
            actual=self.tool.get_pose()
            command_rotation=t3d.quaternions.quat2mat(ready_q)
            actual_rotation=t3d.quaternions.quat2mat(actual.q)
            error_degrees=float(np.degrees(np.arccos(np.clip((np.trace(command_rotation.T@actual_rotation)-1)/2,-1,1))))
            if actual_rotation[2,2]<np.cos(np.deg2rad(35)) or np.linalg.norm(actual.p-ready_p)>.006:
                raise RuntimeError('Prepared actual tool failed upright pose correction: '+json.dumps(dict(rotation_error_degrees=error_degrees,position_error_metres=float(np.linalg.norm(actual.p-ready_p)))))
            self.prepared_placement_rotation=actual_rotation
            ee_pose=sapien.Pose(self.get_arm_pose(self.execution_arm)[:3],self.get_arm_pose(self.execution_arm)[3:])
            self.ee_to_tool=np.linalg.inv(ee_pose.to_transformation_matrix())@self.tool.get_pose().to_transformation_matrix()
        # Only Held neutralization is excluded from the learning trajectory.
        if self.variant=='held' and not self.scene_config.get('placement_prepare_orientation_before_recording'):
            self.pose_move([self.sign*self.scene_config['handoff_x'],self.scene_config['handoff_y'],self.scene_config['handoff_z']],q)
        before=self.tool.get_pose().p.copy()
        for _ in range(150):self.scene.step()
        self.max_grasp_drift=float(np.linalg.norm(self.tool.get_pose().p-before))
        if self.max_grasp_drift>.004:raise RuntimeError('Grasp unstable after lift')
        ee_pose=sapien.Pose(self.get_arm_pose(self.execution_arm)[:3],self.get_arm_pose(self.execution_arm)[3:])
        self.ee_to_tool=np.linalg.inv(ee_pose.to_transformation_matrix())@self.tool.get_pose().to_transformation_matrix()
        if self.scene_config.get('placement_prepare_orientation_before_recording'):
            self.prepared_placement_rotation=t3d.quaternions.quat2mat(self.tool.get_pose().q)

    def move_tool(self,p,q):
        ee=sapien.Pose(p,q).to_transformation_matrix()@np.linalg.inv(self.ee_to_tool)
        self.pose_move(ee[:3,3],t3d.quaternions.mat2quat(ee[:3,:3]))

    def ready_tool_position(self,q):
        c=self.scene_config
        jitter=np.random.RandomState(self.job['seed']+7301).uniform(-1,1,3)
        p=np.array([c['placement_handoff_tool_x'],c['placement_handoff_tool_y'],c['placement_handoff_tool_z']])
        p+=jitter*np.asarray(c.get('handoff_position_jitter',[0.,0.,0.]))
        # Low and centered in the native head image, with real table clearance.
        lowest=(self.tool_mesh.vertices@t3d.quaternions.quat2mat(q).T)[:,2].min()
        p[2]=max(p[2],.775-lowest)
        return p

    def straight_placement_path(self,target,current_q):
        """Local IK along a Cartesian line, using the simulator's own geometry.

        The held demonstration needs translation with constant wrist orientation,
        rather than a joint-space optimizer's intermediate wrist rotations.
        """
        arm=self.execution_arm;entity=getattr(self.robot,arm+'_entity')
        joint=getattr(self.robot,arm+'_ee');links=entity.get_links()
        index=links.index(joint.child_link)
        if not hasattr(self,'placement_pinocchio'):
            self.placement_pinocchio=entity.create_pinocchio_model()
        model=self.placement_pinocchio
        indices=[entity.get_active_joints().index(j) for j in getattr(self.robot,arm+'_arm_joints')]
        mask=np.zeros(len(current_q),dtype=np.int32);mask[indices]=1
        base=entity.get_root_pose();child_to_joint=joint.get_pose_in_child()
        global_rotation=getattr(self.robot,arm+'_global_trans_matrix')@getattr(self.robot,arm+'_delta_matrix')
        bias=getattr(self.robot,arm+'_gripper_bias')-.12
        model.compute_forward_kinematics(current_q)
        initial_joint=base*model.get_link_pose(index)*child_to_joint
        rotation=t3d.quaternions.quat2mat(initial_joint.q)@global_rotation
        initial_p=initial_joint.p+rotation@np.array([bias,0,0])
        initial_q=t3d.quaternions.mat2quat(rotation)
        # Verify the native FK/joint-frame mapping against the real articulation.
        if np.max(np.abs(current_q-entity.get_qpos()))<1e-6:
            actual=np.asarray(self.get_arm_pose(arm))
            if np.linalg.norm(initial_p-actual[:3])>1e-5 or abs(np.dot(initial_q,actual[3:]))<1-1e-6:
                raise RuntimeError('Native straight-path FK frame mismatch')
        target=np.asarray(target);distance=np.linalg.norm(target[:3]-initial_p)
        target_q=target[3:]/np.linalg.norm(target[3:])
        if np.dot(initial_q,target_q)<0:target_q=-target_q
        angle=2*np.arccos(np.clip(np.dot(initial_q,target_q),-1,1))
        if angle>np.deg2rad(3):raise RuntimeError('Prepared wrist orientation changed before straight placement')
        knots=max(2,int(np.ceil(distance/.004))+1)
        full=np.asarray(current_q,dtype=float).copy();samples=[]
        limits=entity.get_qlimits()
        for fraction in np.linspace(0,1,knots):
            p=initial_p+(target[:3]-initial_p)*fraction
            q=initial_q*(1-fraction)+target_q*fraction;q/=np.linalg.norm(q)
            r=t3d.quaternions.quat2mat(q)
            world_joint=sapien.Pose(p-r@np.array([bias,0,0]),t3d.quaternions.mat2quat(r@np.linalg.inv(global_rotation)))
            goal=base.inv()*world_joint*child_to_joint.inv()
            solved,success,error=model.compute_inverse_kinematics(index,goal,initial_qpos=full,
                active_qmask=mask,eps=1e-5,max_iterations=300,dt=.5,damp=1e-6)
            if not success:raise RuntimeError('Straight placement IK failed: '+str(error))
            solved=np.asarray(solved)
            if np.any(solved[indices]<np.maximum(limits[indices,0],-np.pi+.02)) or np.any(solved[indices]>np.minimum(limits[indices,1],np.pi-.02)):
                raise RuntimeError('Straight placement IK violates joint bounds')
            if abs(solved[indices[4]])>self.scene_config['placement_wrist_bend_limit']:
                raise RuntimeError('Straight placement requires excessive wrist bend')
            if np.max(abs(solved[indices]-full[indices]))>.18 and fraction>0:
                raise RuntimeError('Straight placement IK changed joint branch')
            if fraction==0 and np.max(abs(solved[indices]-full[indices]))>.02:
                raise RuntimeError('Straight placement IK initial state mismatch: '+str((solved-full).tolist()))
            full=solved;samples.append(full[indices].copy())
        model.compute_forward_kinematics(full)
        joint_goal=base*model.get_link_pose(index)*child_to_joint
        ee_goal_rotation=t3d.quaternions.quat2mat(joint_goal.q)@global_rotation
        ee_goal_p=joint_goal.p+ee_goal_rotation@np.array([bias,0,0])
        ee_goal_q=t3d.quaternions.mat2quat(ee_goal_rotation)
        print('STRAIGHT_ENDPOINT '+json.dumps(dict(target=target.tolist(),fk=list(ee_goal_p)+list(ee_goal_q),joint_goal=full.tolist())),flush=True)
        if np.linalg.norm(ee_goal_p-target[:3])>.0001 or abs(np.dot(ee_goal_q,target_q))<1-1e-5:
            raise RuntimeError('Straight placement inverse/forward kinematics mismatch')
        samples=np.asarray(samples)
        steps=max(80,int(np.ceil(distance/self.scene_config.get('placement_translation_speed',.10)*250)))
        clock=np.linspace(0,1,steps);progress=10*clock**3-15*clock**4+6*clock**5
        position=np.column_stack([np.interp(progress,np.linspace(0,1,knots),samples[:,j]) for j in range(6)])
        velocity=np.gradient(position,1/250,axis=0);velocity[[0,-1]]=0
        hold=self.scene_config.get('placement_terminal_hold_steps',50)
        position=np.vstack([position,np.repeat(position[-1:],hold,axis=0)])
        velocity=np.vstack([velocity,np.zeros((hold,6))])
        travel=np.abs(np.diff(position,axis=0)).sum(0);net=np.abs(position[-1]-position[0])
        if np.max(travel-net)>.35:raise RuntimeError('Straight placement has unnecessary joint backtracking')
        return dict(status='Success',position=position,velocity=velocity)

    def placement_pose(self):
        xy=np.array(self.support_centers[self.destination]);current=np.array(self.get_arm_pose(self.execution_arm)[3:])
        # Functional end up: the narrow handle enters first. Keep its lowest
        # point above the rim until release, avoiding scraping the rim while held.
        upright=self.scene_config.get('placement_functional_end_up',False)
        base_rotation=np.eye(3) if upright else t3d.euler.euler2mat(np.pi,0,0)
        options=[]
        self.stage_height=self.scene_config.get('placement_stage_height',.08)
        rotations=[]
        if self.variant=='full':
            r0=t3d.quaternions.quat2mat(self.tool.get_pose().q)
            if self.destination=='holder':
                source=r0[:,2];target=np.array([0.,0.,-1.]);cross=np.cross(source,target);cos=np.dot(source,target)
                k=np.array([[0.,-cross[2],cross[1]],[cross[2],0.,-cross[0]],[-cross[1],cross[0],0.]])
                r0=(np.eye(3)+k+k@k/max(1e-8,1+cos))@r0
            for yaw in [0,15,-15,30,-30]:
                rotations.append(t3d.euler.euler2mat(0,0,np.deg2rad(yaw))@r0)
        # Reachable vertical/tilted poses keep the handle above the rim.
        for tilt in ([0,15,-15,30] if self.destination=='holder' else [0,15,-15,25]):
            for yaw in np.linspace(-np.pi,np.pi,13)[:-1]:
                rotations.append(t3d.euler.euler2mat(0,0,yaw)@t3d.euler.euler2mat(np.deg2rad(tilt),0,0)@base_rotation)
        if self.scene_config.get('placement_prepare_orientation_before_recording'):
            rotations=[]
            inverse=np.linalg.inv(self.ee_to_tool)
            # Raise the actual wrist offset with the smallest useful tool tilt.
            # Knife and spoon have different handle frames: a fixed world-X tilt
            # leaves one tool unreachable. Rotate about the axis perpendicular
            # to its own horizontal wrist offset, then align the wrist outward.
            direction=np.cross(inverse[:3,3],np.array([0.,0.,1.]))
            direction[2]=0.;direction/=max(np.linalg.norm(direction),1e-8)
            for tilt in ([0,10,20,30] if upright else [0,15,-15,30,-30]):
                r0=(t3d.axangles.axangle2mat(direction,np.deg2rad(tilt)) if upright else t3d.euler.euler2mat(np.deg2rad(tilt),0,0)@base_rotation)
                offset=r0@inverse[:3,3]
                yaw=(np.pi if self.sign<0 else 0)-np.arctan2(offset[1],offset[0])
                for delta in [0,-15,15,-30,30]:
                    rotations.append(t3d.euler.euler2mat(0,0,yaw+np.deg2rad(delta))@r0)
        if hasattr(self,'prepared_placement_rotation'):
            rotations=[self.prepared_placement_rotation]
        for r in rotations:
            v=self.tool_mesh.vertices@r.T
            bottom=.740+(self.geometry[self.destination]['height']+self.scene_config['placement_release_bottom_rim_clearance'] if upright else (.018 if self.destination=='holder' else .026))
            p=np.r_[xy,bottom-v[:,2].min()]
            ee=sapien.Pose(p,t3d.quaternions.mat2quat(r)).to_transformation_matrix()@np.linalg.inv(self.ee_to_tool)
            ep=ee[:3,3];q=t3d.quaternions.mat2quat(ee[:3,:3])
            minimum=1.045 if self.destination=='holder' else 1.025
            if self.scene_config.get('placement_style')=='outer_side_v2':
                minimum=self.scene_config['placement_release_wrist_height']
            if ep[2]<minimum:p[2]+=minimum-ep[2];ep[2]=minimum
            if not(-.49<ep[0]<.49 and -.35<ep[1]<.16 and .87<ep[2]<1.20):continue
            side=self.sign*(ep[0]-xy[0]);front=ep[1]-xy[1]
            if self.scene_config.get('placement_style')=='outer_side_v2':
                # The wrist must stay outside its own container, rather than
                # between the native head camera and the container opening.
                margin=self.scene_config.get('placement_preparation_margin',0.) if getattr(self,'choosing_preparation',False) else 0.
                if side<self.scene_config['placement_side_clearance']+margin:continue
                if front < -self.scene_config['placement_front_tolerance']+margin:continue
                score=2*(1-abs(np.dot(q,current)))+2*abs(front)-side
                if upright:score+=2*(1-r[2,2])
            else:score=2*(1-abs(np.dot(q,current)))+abs(ep[1]+.1)
            options.append((score,p,t3d.quaternions.mat2quat(r)))
        options.sort(key=lambda x:x[0])
        planner=getattr(self.robot,self.execution_arm+'_plan_path');entity=getattr(self.robot,self.execution_arm+'_entity')
        joints=getattr(self.robot,self.execution_arm+'_arm_joints');indices=[entity.get_active_joints().index(j) for j in joints]
        for _,p,q in options:
            outer=self.scene_config.get('placement_style')=='outer_side_v2'
            self.stage_height=self.scene_config.get('placement_stage_height',.08)
            if outer and self.destination=='holder' and self.scene_config.get('placement_holder_tip_clearance'):
                lowest=p[2]+(self.tool_mesh.vertices@t3d.quaternions.quat2mat(q).T)[:,2].min()
                rim=.740+self.geometry['holder']['height']
                self.stage_height=max(self.stage_height,rim+self.scene_config['placement_holder_tip_clearance']-lowest)
            entry=np.array([self.sign*self.scene_config['placement_entry_offset'],0,self.stage_height]) if outer else np.array([0,0,self.stage_height])
            withdrawal=np.array([self.sign*self.scene_config['placement_withdraw_offset'],0,.06]) if outer else np.array([0,0,.15])
            self.placement_entry=entry;self.placement_withdrawal=withdrawal
            if not self.need_plan:
                if self.scene_config.get('placement_lift_before_translation'):
                    self.placement_lift=self.tool.get_pose().p.copy();self.placement_lift[2]=max(self.placement_lift[2],(p+entry)[2])
                return p,q
            targets=[p+entry,p]
            if self.scene_config.get('placement_withdraw_after_release',True):targets.append(p+withdrawal)
            if self.scene_config.get('placement_lift_before_translation'):
                start=self.ready_tool_position(q) if getattr(self,'choosing_preparation',False) else self.tool.get_pose().p.copy()
                lift=start.copy();lift[2]=max(start[2],(p+entry)[2])
                self.placement_lift=lift
                targets=[lift]+targets
            current_q=entity.get_qpos().copy();paths=[]
            try:
                if getattr(self,'choosing_preparation',False):
                    low_p=self.ready_tool_position(q)
                    high_p=low_p.copy();high_p[2]=max(high_p[2],self.scene_config.get('placement_preparation_tool_height',high_p[2]))
                    ready=sapien.Pose(high_p,q).to_transformation_matrix()@np.linalg.inv(self.ee_to_tool)
                    ready_pose=list(ready[:3,3])+list(t3d.quaternions.mat2quat(ready[:3,:3]))
                    preparation=planner(ready_pose,last_qpos=current_q)
                    if preparation.get('status')!='Success':continue
                    current_q[indices]=preparation['position'][-1]
                    low=sapien.Pose(low_p,q).to_transformation_matrix()@np.linalg.inv(self.ee_to_tool)
                    lower=self.straight_placement_path(list(low[:3,3])+list(t3d.quaternions.mat2quat(low[:3,:3])),current_q)
                    current_q[indices]=lower['position'][-1]
                for point in targets:
                    ee=sapien.Pose(point,q).to_transformation_matrix()@np.linalg.inv(self.ee_to_tool)
                    pose=list(ee[:3,3])+list(t3d.quaternions.mat2quat(ee[:3,:3]))
                    if hasattr(self,'prepared_placement_rotation') or getattr(self,'choosing_preparation',False):
                        path=self.straight_placement_path(pose,current_q)
                    else:path=planner(pose,last_qpos=current_q)
                    if path.get('status')!='Success':break
                    if self.scene_config.get('placement_prepare_orientation_before_recording') and np.max(np.abs(path['position'][:,4]))>self.scene_config['placement_wrist_bend_limit']:
                        raise RuntimeError('Placement requires excessive wrist bend')
                    paths.append(path);current_q[indices]=path['position'][-1]
                if len(paths)==len(targets):
                    if getattr(self,'choosing_preparation',False):
                        self.preparation_path=preparation;self.preparation_lower_path=lower
                    self.placement_paths=paths
                    print('PLACEMENT_CHOICE '+json.dumps(dict(p=p.tolist(),q=q.tolist(),entry=entry.tolist(),withdrawal=withdrawal.tolist())),flush=True)
                    return p,q
            except RuntimeError as error:
                print('PLACEMENT_PATH_REJECT '+str(error),flush=True)
                continue
        raise RuntimeError('No smooth complete placement path')

    def play_once(self):
        self.source_support=self.validate_source()
        self.snapshot('source_initial')
        if self.variant=='full':self.record_start()
        self.grasp()
        if self.variant=='held':self.record_start()
        self.tracking=True;self.previous_position=self.tool.get_pose().p.copy()
        self.held_for_placement=True;self.expert_phase='placement_planning'
        self.expert_quality=dict(max_grasp_translation_metres=0.,max_grasp_rotation_degrees=0.,
            max_held_support_impulse=0.,minimum_functional_axis_z=1.)
        p,q=self.placement_pose()
        name=self.execution_arm+'_plan_path';original=getattr(self.robot,name)
        if self.need_plan:
            cached=list(self.placement_paths);setattr(self.robot,name,lambda *a,**kw:cached.pop(0))
        try:
            if self.scene_config.get('placement_lift_before_translation'):
                self.expert_phase='clearance_lift'
                self.move_tool(self.placement_lift,q)
                self.snapshot('after_clearance_lift')
            self.expert_phase='translation_above_target'
            self.move_tool(p+self.placement_entry,q)
            self.snapshot('above_destination')
            if self.scene_config.get('placement_functional_end_up'):
                actual=self.tool.get_pose().p
                if np.linalg.norm(actual-(p+self.placement_entry))>.008:
                    raise RuntimeError('Expert entry failed actual tool position tracking: '+json.dumps(dict(actual=actual.tolist(),expected=(p+self.placement_entry).tolist())))
            self.expert_phase='vertical_descent'
            self.move_tool(p,q)
            self.snapshot('before_release')
            xy=np.asarray(self.support_centers[self.destination]);ee=np.asarray(self.get_arm_pose(self.execution_arm))
            self.placement_geometry=dict(style=self.scene_config.get('placement_style','legacy'),
                wrist_outside_target_metres=float(self.sign*(ee[0]-xy[0])),
                wrist_y_relative_to_target_metres=float(ee[1]-xy[1]),
                release_ee=ee.tolist(),target_xy=xy.tolist(),
                entry_offset=self.placement_entry.tolist(),withdraw_offset=self.placement_withdrawal.tolist())
            if self.scene_config.get('placement_style')=='outer_side_v2':
                if self.placement_geometry['wrist_outside_target_metres']<self.scene_config['placement_side_clearance']-.01:
                    raise RuntimeError('Actual release wrist is not on outer side')
                if self.placement_geometry['wrist_y_relative_to_target_metres'] < -self.scene_config['placement_front_tolerance']-.01:
                    raise RuntimeError('Actual release wrist blocks the frontal approach')
            if self.scene_config.get('placement_functional_end_up'):
                quality=self.expert_quality;c=self.scene_config
                if quality['max_grasp_translation_metres']>c['placement_max_grasp_translation'] or quality['max_grasp_rotation_degrees']>c['placement_max_grasp_rotation_degrees']:
                    raise RuntimeError('Expert grasp slipped during placement: '+json.dumps(quality))
                if quality['max_held_support_impulse']>c['placement_max_held_support_impulse']:
                    raise RuntimeError('Expert tool struck a container before release: '+json.dumps(quality))
                if quality['minimum_functional_axis_z']<np.cos(np.deg2rad(35)):
                    raise RuntimeError('Expert functional end did not remain upward: '+json.dumps(quality))
            self.held_for_placement=False;self.expert_phase='open_gripper'
            self.move(self.open_gripper(ArmTag(self.execution_arm)))
            if self.scene_config.get('placement_withdraw_after_release',True):
                self.expert_phase='withdrawal'
                self.move_tool(p+self.placement_withdrawal,q)
                if not self.plan_success:raise RuntimeError('Withdrawal motion planning failed')
        finally:setattr(self.robot,name,original)
        for i in range(700):
            self.scene.step()
            if self.save_data and i%self.save_freq==0:self._update_render();self._take_picture()
        self.snapshot('final')
        self.info['scene']=deepcopy(self.handoff_scene);self.info['outcome']=self.outcome()
        return self.info

    def events(self):
        support=robot=table=False
        held=bool(getattr(self,'held_for_placement',False))
        if held:
            tool=self.tool.get_pose().to_transformation_matrix()
            ee=self.get_arm_pose(self.execution_arm)
            predicted=sapien.Pose(ee[:3],ee[3:]).to_transformation_matrix()@self.ee_to_tool
            error=predicted[:3,:3].T@tool[:3,:3]
            quality=self.expert_quality
            quality['max_grasp_translation_metres']=max(quality['max_grasp_translation_metres'],float(np.linalg.norm(tool[:3,3]-predicted[:3,3])))
            quality['max_grasp_rotation_degrees']=max(quality['max_grasp_rotation_degrees'],float(np.degrees(np.arccos(np.clip((np.trace(error)-1)/2,-1,1)))))
            quality['minimum_functional_axis_z']=min(quality['minimum_functional_axis_z'],float(tool[2,2]))
        for c in self.scene.get_contacts():
            names={b.entity.name for b in c.bodies};impulse=sum(float(np.linalg.norm(p.impulse)) for p in c.points)
            if held and self.tool.get_name() in names and any(a.get_name() in names for a in self.supports.values()):
                quality['max_held_support_impulse']=max(quality['max_held_support_impulse'],impulse)
            if self.tool.get_name() in names and impulse>1e-8:
                support|=self.supports[self.destination].get_name() in names;robot|=bool(names&self.robot_links);table|='table' in names
            if any(a.get_name() in names for a in self.supports.values()) and names&self.robot_links:
                if impulse>self.max_support_robot_impulse:
                    self.max_support_robot_contact=dict(phase=getattr(self,'expert_phase','preparation'),names=sorted(names),impulse=impulse)
                self.max_support_robot_impulse=max(self.max_support_robot_impulse,impulse)
        p=self.tool.get_pose().p;drift=float(np.linalg.norm(p-self.previous_position));self.previous_position=p.copy()
        self.support_contact=support;self.robot_contact=robot;self.table_contact=table
        self.stable_count=self.stable_count+1 if support and not robot and not table and drift<.00025 else 0

    def outcome(self):
        pose=self.tool.get_pose();r=t3d.quaternions.quat2mat(pose.q)
        v=self.tool_mesh.vertices@r.T+pose.p;xy=np.array(self.support_centers[self.destination]);geom=self.geometry[self.destination]
        inside=(v[:,2]<.740+geom['height']-.012)&(np.linalg.norm(v[:,:2]-xy,axis=1)<geom['radius']*.85)
        g=float(getattr(self.robot,'get_'+self.execution_arm+'_gripper_val')())
        ok=self.stable_count>=125 and g>.8 and self.max_support_robot_impulse<.025 and inside.mean()>.1
        return dict(success=bool(ok),stable_physics_steps=self.stable_count,correct_support_contact=getattr(self,'support_contact',False),
                    table_contact=self.table_contact,robot_tool_contact=getattr(self,'robot_contact',False),gripper=g,
                    inside_vertex_fraction=float(inside.mean()),max_support_robot_impulse=self.max_support_robot_impulse,
                    max_support_robot_contact=getattr(self,'max_support_robot_contact',None),max_grasp_drift=getattr(self,'max_grasp_drift',None),expert_quality=deepcopy(getattr(self,'expert_quality',None)),scene=self.scene_record())

    def check_success(self):return bool(self.tracking and self.outcome()['success'])
