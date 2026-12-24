"""New-task-only instrumentation around the existing RoboTwin expert API."""
from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import sapien.core as sapien
from envs._base_task import Base_Task
from envs.utils import ArmTag

COLORS={'red':[.8,.055,.035,1.],'blue':[.025,.20,.85,1.]}

class TaskBase(Base_Task):
    def setup_demo(self, **kwargs):
        self.spec=deepcopy(kwargs.pop('spec'));self.scene_config=deepcopy(kwargs['scene_config'])
        self.scene_seed=int(kwargs['seed']);self.tracking=False
        self.requested_save=bool(kwargs.get('save_data'));kwargs['save_data']=False
        super()._init_task_env_(**kwargs)
        self.instruction=self.spec['instruction'];self.step_lim=600
        self.initial_scene=self.scene_record();self.policy_initial=None
        for arm in ('left','right'):
            native=getattr(self.robot,arm+'_plan_path')
            def checked(*args,_native=native,**kw):
                r=_native(*args,**kw)
                print('PLAN',json.dumps(dict(target=np.asarray(args[0]).tolist() if args else None,status=r.get('status'),constraint=kw.get('constraint_pose')),default=str),flush=True)
                if r.get('status')=='Success':
                    q=np.asarray(r['position'])
                    if np.max(np.abs(np.diff(q,axis=0)).sum(axis=0))>np.pi:
                        raise RuntimeError('Expert motion quality rejected: joint segment exceeds pi')
                return r
            setattr(self.robot,arm+'_plan_path',checked)
        self._native_scene_step=self.scene.step
        def stepped():
            self._native_scene_step()
            if self.tracking:self.record_events()
        self.scene.step=stepped

    def fixed_grasp(self,actor,arm,pre=.05):
        """Use the annotated contact frame without the native yaw-search heuristic."""
        contact=actor.get_contact_point(0,'matrix')
        convert=np.array([[0,0,1],[-1,0,0],[0,-1,0]])
        rot=contact[:3,:3]@convert
        q=__import__('transforms3d').quaternions.mat2quat(rot).tolist()
        for distance in (.12+pre,.12):
            pose=(contact[:3,3]-rot[:,0]*distance).tolist()+q
            self.accurate_move(arm,pose)
            if not self.plan_success:raise RuntimeError('Fixed-contact grasp planning failed')
        self.move(self.close_gripper(arm))
        self.snapshot('grasp')

    def accurate_move(self,arm,pose):
        # Compensate the native planner's small fixed calibration residual by
        # observed EEF feedback; every correction is an ordinary robot motion.
        desired=np.asarray(pose,dtype=float);command=desired.copy()
        t3d=__import__('transforms3d')
        for _ in range(3):
            self.move(self.move_to_pose(arm,command.tolist()))
            if not self.plan_success:return
            for _settle in range(120):self.scene.step()
            actual=np.asarray(self.get_arm_pose(arm))
            command[:3]+=desired[:3]-actual[:3]
            rc=t3d.quaternions.quat2mat(command[3:]);ra=t3d.quaternions.quat2mat(actual[3:]);rd=t3d.quaternions.quat2mat(desired[3:])
            command[3:]=t3d.quaternions.mat2quat(rd@ra.T@rc)

    def begin_policy(self):
        self.policy_initial=self.scene_record()
        self.framing_verification=self.verify_framing()
        self.inactive_arm='right' if self.execution_arm=='left' else 'left'
        self.inactive_initial=np.array(self.get_arm_pose(self.inactive_arm)[:3])
        self.inactive_max_motion=0.;self.stable_count=0
        self.tracking=True;self.save_data=self.requested_save;self.FRAME_IDX=0
        if self.save_data:self._update_render();self._take_picture()
        self.snapshot('initial')

    def verify_framing(self):
        import itertools
        points=[]
        def bounds(lo,hi):points.extend(itertools.product(*zip(lo,hi)))
        if self.spec['task']==7:
            for a in self.drawers.values():
                p=a.get_pose().p
                bounds(p+[-.113,-.235,0],p+[.113,.112,.155])
            for a in self.markers.values():
                p=a.get_pose().p
                bounds(p+[-.065,-.065,-.005],p+[.065,.065,.11])
        else:
            for xy in self.holder_centers.values():
                h=self.scene_config['holder_inner_half']+.004
                bounds([xy[0]-h,xy[1]-h,.74],[xy[0]+h,xy[1]+h,.74+self.scene_config['holder_height']])
            lo=[-.019,-.078,-.011];hi=[.017,.099,.011]
            local=np.array(list(itertools.product(*zip(lo,hi))))
            pose=self.target.get_pose();rot=__import__('transforms3d').quaternions.quat2mat(pose.q)
            points.extend(local@rot.T+pose.p)
        camera=self.cameras.get_config()['head_camera']
        world=np.c_[np.asarray(points),np.ones(len(points))]
        xyz=(np.asarray(camera['extrinsic_cv'])@world.T).T[:,:3]
        uv=(np.asarray(camera['intrinsic_cv'])@xyz.T).T;uv=uv[:,:2]/uv[:,2:3]
        lo,hi=uv.min(axis=0),uv.max(axis=0)
        valid=bool((xyz[:,2]>0).all() and (lo>[6,6]).all() and (hi<[634,474]).all())
        if not valid:raise RuntimeError(f'Head camera crops relevant objects: {lo.tolist()} {hi.tolist()}')
        return dict(verified=True,pixel_bounds=[lo.tolist(),hi.tolist()],view='head_camera',center_x_world=0.)

    def settle(self,n=400):
        for i in range(n):
            self.scene.step()
            if self.save_data and i%self.save_freq==0:self._update_render();self._take_picture()
        if self.save_data:self._update_render();self._take_picture()

    def base_record(self):
        return dict(seed=self.scene_seed,execution_arm=self.execution_arm,
            left_ee=list(self.get_arm_pose('left')),right_ee=list(self.get_arm_pose('right')))

    def record_inactive(self):
        self.inactive_max_motion=max(self.inactive_max_motion,float(np.linalg.norm(
            np.array(self.get_arm_pose(self.inactive_arm)[:3])-self.inactive_initial)))

    def nearest_arm(self,point):
        p=np.asarray(point)
        distances={a:float(np.linalg.norm(p-np.array(self.get_arm_pose(a)[:3]))) for a in ('left','right')}
        expected='left' if point[0]<0 else 'right'
        # Native symmetric home poses should agree with side assignment.
        arm=min(distances,key=distances.get)
        if arm!=expected:raise RuntimeError('Nearest-arm and symmetric layout disagree')
        return arm,distances

    def box(self, name, center, half, color, static=True):
        b=self.scene.create_actor_builder()
        if static:b.set_physx_body_type('static')
        mat=sapien.render.RenderMaterial(base_color=color,roughness=.55,metallic=0.)
        b.add_box_collision(half_size=half,material=self.scene.default_physical_material)
        b.add_box_visual(half_size=half,material=mat)
        a=b.build(name=name);a.set_pose(sapien.Pose(center));return a

    def snapshot(self,label):
        if not getattr(self,'debug_directory',None):return
        import imageio.v2 as imageio
        p=Path(self.debug_directory);p.mkdir(parents=True,exist_ok=True)
        obs=self.get_obs()
        imageio.imwrite(p/(label+'_head_camera.png'),obs['observation']['head_camera']['rgb'])
        (p/(label+'_scene.json')).write_text(json.dumps(self.scene_record(),indent=2))

    def active_open(self):
        return bool(self.is_left_gripper_open() if self.execution_arm=='left' else self.is_right_gripper_open())

    def check_success(self):return bool(self.tracking and self.outcome()['success'])

    def close_env(self,clear_cache=False):
        self.tracking=False
        if hasattr(self,'_native_scene_step'):
            self.scene.step=self._native_scene_step;del self._native_scene_step
        return super().close_env(clear_cache=clear_cache)
