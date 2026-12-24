"""Physical two-held-object pilot; the instruction selects only the placing arm."""
from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import sapien.core as sapien
import transforms3d as t3d
from envs._base_task import Base_Task
from envs.utils import ArmTag
from envs.utils.actor_utils import Actor

UPRIGHT = t3d.euler.euler2quat(np.pi / 2, 0, 0)


class Task1Held(Base_Task):
    def setup_demo(self, **kwargs):
        self.scene_config = deepcopy(kwargs['scene_config'])
        self.pair = kwargs.pop('pair')
        self.layout = kwargs.pop('layout')
        self.target = kwargs.pop('target')
        default_order = self.scene_config.get('initialization_order_by_pair_layout', {}).get('_'.join(self.pair)+f'_layout{self.layout}', ['left','right'])
        self.initialization_order = kwargs.pop('initialization_order', default_order)
        self.assignment = dict(zip(('left', 'right'), self.pair[::1 if self.layout == 0 else -1]))
        self.execution_arm = next(a for a, k in self.assignment.items() if k == self.target)
        self.tracking = False
        self.video_callback = None
        kwargs['save_data'] = False
        super()._init_task_env_(**kwargs)
        contact_config = self.scene_config['gripper_contact']
        pads = self.scene.create_physical_material(contact_config['static_friction'], contact_config['dynamic_friction'], 0.)
        for entity in (self.robot.left_entity, self.robot.right_entity):
            entity.sleep_threshold = contact_config['sleep_threshold']
            entity.solver_position_iterations = contact_config['solver_position_iterations']
            entity.solver_velocity_iterations = contact_config['solver_velocity_iterations']
            for link in entity.get_links():
                if link.name in self.robot.gripper_name:
                    for shape in link.get_collision_shapes():
                        shape.set_physical_material(pads)
        for joints in (self.robot.left_gripper, self.robot.right_gripper):
            for joint, _, _ in joints:
                joint.set_drive_property(stiffness=contact_config['stiffness'], damping=contact_config['damping'])
        self.instruction = f'Place the {self.target} on the rack.'
        self.initial = self.scene_record()
        self.handoff = None
        self.grasp_details = {}
        self.stable_count = 0
        self.max_inactive_displacement = 0.
        self.max_inactive_ee_displacement = 0.
        self.previous_position = self.objects[self.target].get_pose().p.copy()
        native = self.scene.step
        self._native_step = native
        self.physics_steps = 0
        def observed_step():
            native()
            self.physics_steps += 1
            if self.tracking:
                self.record_events()
            if self.video_callback and self.physics_steps % 10 == 0:
                self.video_callback()
        self.scene.step = observed_step

    def get_obs(self):
        """Use only native head and both wrist channels, also for future collection."""
        obs = super().get_obs()
        channels = ('head_camera', 'left_camera', 'right_camera')
        assert all(name in obs['observation'] for name in channels), 'Missing required camera'
        obs['observation'] = {name: obs['observation'][name] for name in channels}
        return obs

    def add_asset(self, kind, xy, z, static=False):
        import trimesh
        root = Path(self.scene_config['asset_root']) / kind
        data = json.loads((root/'model_data.json').read_text())
        scale = np.asarray(data['scale'], dtype=float)
        meshes = [trimesh.load(root/name, force='mesh', process=False) for name in ('visual.glb', 'collision.glb')]
        vertices = np.concatenate([m.vertices for m in meshes]) * scale
        if kind == 'rack':
            factor = self.scene_config['rack_width'] / np.ptp(vertices[:, 0])
            depth_factor = self.scene_config.get('rack_depth', np.ptp(vertices[:, 2])*factor) / np.ptp(vertices[:, 2])
            horizontal_scale = np.array([factor, 1., depth_factor])
            scale *= horizontal_scale
            vertices *= horizontal_scale
        data['scale'] = scale.tolist()
        rotation = t3d.quaternions.quat2mat(UPRIGHT)
        # Handle points inward for both Cup layouts. This is layout-dependent,
        # never target-dependent, so paired instructions share a physical state.
        if kind == 'cup':
            side = next(a for a, k in self.assignment.items() if k == kind)
            rotation = t3d.euler.euler2mat(0, 0, -np.pi/2 if side == 'left' else np.pi/2) @ rotation
        world = vertices @ rotation.T
        position = np.array([*xy, z-world[:, 2].min()+.0005])
        builder = self.scene.create_actor_builder()
        builder.set_physx_body_type('static' if static else 'dynamic')
        builder.add_multiple_convex_collisions_from_file(filename=str(root/'collision.glb'), scale=scale.tolist())
        builder.add_visual_from_file(filename=str(root/'visual.glb'), scale=scale.tolist())
        entity = builder.build(name=kind)
        entity.set_pose(sapien.Pose(position, t3d.quaternions.mat2quat(rotation)))
        actor = Actor(entity, data, mass=.08)
        if not static:
            for body in entity.get_components():
                if isinstance(body, sapien.physx.PhysxRigidDynamicComponent):
                    body.sleep_threshold = self.scene_config['gripper_contact']['sleep_threshold']
        self.geometry[kind] = dict(min=world.min(0), max=world.max(0), rotation=rotation, origin=position)
        return actor

    def load_actors(self):
        c = self.scene_config
        self.geometry = {}
        self.supports = {'rack': self.add_asset('rack', c['rack_xy'], c['table_height'], True)}
        self.rack_top = self.supports['rack'].get_pose().p[2] + self.geometry['rack']['max'][2]
        self.objects = {}
        for side, kind in self.assignment.items():
            xy = [c.get('source_center_x', 0.)+(-1 if side == 'left' else 1)*c['source_x'], c.get('source_y_by_type', {}).get(kind, c['source_y'])]
            self.objects[kind] = self.add_asset(kind, xy, c['table_height'])
            self.add_prohibit_area(self.objects[kind], padding=.025)

    def scene_record(self):
        return dict(objects={n:dict(position=a.get_pose().p.tolist(), quaternion=a.get_pose().q.tolist()) for n,a in self.objects.items()},
                    supports={n:dict(position=a.get_pose().p.tolist(), quaternion=a.get_pose().q.tolist()) for n,a in self.supports.items()},
                    left_ee=list(self.get_arm_pose('left')), right_ee=list(self.get_arm_pose('right')))

    def debug(self, stage):
        print('STAGE '+stage+' '+json.dumps(self.scene_record()), flush=True)
        if getattr(self, 'debug_directory', None):
            import imageio.v2 as imageio
            self.debug_directory.mkdir(parents=True, exist_ok=True)
            for name, camera in self.get_obs()['observation'].items():
                if 'rgb' in camera:
                    imageio.imwrite(self.debug_directory/f'{stage}_{name}.png', camera['rgb'])

    def choose_grasp_pose(self, actor, arm_tag, pre_dis=.1, target_dis=0, contact_point_id=None):
        side = str(arm_tag)
        kind = self.assignment[side]
        sign = -1 if side == 'left' else 1
        pose = actor.get_pose().to_transformation_matrix()
        up = pose[:3, 1]
        outward = np.array([sign, 0., 0.])
        if kind == 'cup':
            # Cup diameter is larger than the gripper opening. Pinch its outer
            # rim vertically, opposite the inward-facing handle. Body axis is
            # 23.5 mm off-origin and radius is 53 mm, hence outer rim at 76.5 mm.
            contact = pose[:3, 3] + outward*.0765 + up*.140
            angles = (0., .02, .04, .06, .08)
        else:
            # Local rim annotations only; visual/collision geometry is unchanged.
            radius = .103 if kind == 'plate' else .059
            height = .0395 if kind == 'plate' else .045
            contact = pose[:3, 3] + outward*radius + up*height
            angles = (.6, .75, .9, 1.05, .45)
        candidates = []
        for angle in angles:
            approach = -np.sin(angle)*outward-np.cos(angle)*up
            closing = np.cos(angle)*outward-np.sin(angle)*up
            rotation = np.column_stack((approach, closing, np.cross(approach, closing)))
            for roll in (0., np.pi):
                q = t3d.quaternions.mat2quat(rotation @ t3d.euler.euler2mat(roll, 0, 0)).tolist()
                pre = (contact-(.12+pre_dis)*approach).tolist()+q
                grasp = (contact-(.12+target_dis)*approach).tolist()+q
                candidates.append((pre, grasp, angle, roll))
        planner = getattr(self.robot, side+'_plan_multi_path')
        prepaths = planner([x[0] for x in candidates])
        grasppaths = planner([x[1] for x in candidates])
        choices = []
        for i, c in enumerate(candidates):
            if any(r['status'][i] != 'Success' for r in (prepaths, grasppaths)):
                continue
            travel = [np.abs(np.diff(np.asarray(r['position'][i]), axis=0)).sum(0) for r in (prepaths, grasppaths)]
            if any(t.max() > np.pi for t in travel):
                continue
            choices.append((float(sum(t.sum() for t in travel)), i))
        if not choices:
            print('GRASP_REJECTED '+json.dumps(dict(side=side, kind=kind, pre_status=prepaths['status'], grasp_status=grasppaths['status']), default=str), flush=True)
            raise RuntimeError(f'No legal side grasp: {side} {kind}')
        cost, i = min(choices)
        pre, grasp, angle, roll = candidates[i]
        self.grasp_details[side] = dict(kind=kind, contact=contact.tolist(), pre=pre, grasp=grasp, angle=angle, roll=roll, cost=cost)
        print('GRASP '+json.dumps(self.grasp_details[side]), flush=True)
        return pre, grasp

    def prepare_handoff(self):
        self.debug('initial')
        # Initialization order is fixed per paired scene, never per target.
        for side in self.initialization_order:
            arm = ArmTag(side)
            self.move(self.grasp_actor(self.objects[self.assignment[side]], arm, pre_grasp_dis=.08))
            self.debug(side+'_grasp')
            kind = self.assignment[side]
            lift = self.scene_config.get('lift_distance_by_type', {}).get(kind, self.scene_config['lift_distance'])
            self.move(self.move_by_displacement(arm, z=lift))
            for _ in range(120):
                self.scene.step()
            self.debug(side+'_lift')
            if not self.plan_success:
                raise RuntimeError(f'{side} grasp/lift planning failed')
            kind = self.assignment[side]
            if self.objects[kind].get_pose().p[2]-self.initial['objects'][kind]['position'][2] < .08:
                raise RuntimeError(f'{side} {kind} did not lift physically')
        before = {k:a.get_pose().p.copy() for k,a in self.objects.items()}
        for _ in range(150):
            self.scene.step()
        self.grasp_checks = {}
        for k, actor in self.objects.items():
            lift = float(actor.get_pose().p[2]-self.initial['objects'][k]['position'][2])
            drift = float(np.linalg.norm(actor.get_pose().p-before[k]))
            contacts = len(self.get_gripper_actor_contact_position(k))
            self.grasp_checks[k] = dict(lift_m=lift, drift_m=drift, gripper_contact_points=contacts)
            if lift < .08 or drift > .004 or not contacts:
                raise RuntimeError(f'Unstable physical handoff: {k} {self.grasp_checks[k]}')
        self.handoff = self.scene_record()
        self.prefix_path_counts = {a:(len(getattr(self, a+'_joint_path')) if self.need_plan else getattr(self, a+'_cnt')) for a in ('left','right')}
        self.previous_position = self.objects[self.target].get_pose().p.copy()
        self.tracking = True
        self.debug('held_start')

    def play_once(self):
        arm = ArmTag(self.execution_arm)
        obj = self.objects[self.target]
        current = obj.get_pose().to_transformation_matrix()
        desired = self.geometry[self.target]['rotation']
        ee = np.asarray(self.get_arm_pose(self.execution_arm))
        placement_xy = self.scene_config.get('placement_xy_by_arm', {}).get(self.execution_arm, self.scene_config['rack_xy'])
        self.placement_xy = np.asarray(placement_xy)
        goal = np.array([*placement_xy, self.rack_top-self.geometry[self.target]['min'][2]+self.scene_config['placement_clearance']])
        clearance = self.scene_config.get('above_clearance_by_type', {}).get(self.target, self.scene_config['above_clearance'])
        high = goal + [0, 0, clearance]
        choices = []
        planner = getattr(self.robot, self.execution_arm+'_plan_multi_path')
        for yaw in (0., np.pi/4, -np.pi/4, np.pi/2, -np.pi/2, np.pi, 3*np.pi/4, -3*np.pi/4):
            correction = t3d.euler.euler2mat(0,0,yaw) @ desired @ current[:3,:3].T
            q = t3d.quaternions.mat2quat(correction @ t3d.quaternions.quat2mat(ee[3:]))
            offset = correction @ (current[:3,3]-ee[:3])
            poses = [(high-offset).tolist()+q.tolist(), (goal-offset).tolist()+q.tolist()]
            paths = planner(poses+[ee.tolist()]*8)
            if any(paths['status'][i] != 'Success' for i in (0,1)):
                continue
            travel = [np.abs(np.diff(np.asarray(paths['position'][i]),axis=0)).sum(0) for i in (0,1)]
            if any(t.max() > np.pi for t in travel):
                continue
            choices.append((float(sum(t.sum() for t in travel)+2*abs(yaw)),q,offset,yaw))
        if not choices:
            raise RuntimeError('No legal direct upright placement')
        _,q,offset,yaw = min(choices,key=lambda x:x[0])
        self.placement = dict(object_goal=goal.tolist(), ee_high=(high-offset).tolist()+q.tolist(), ee_low=(goal-offset).tolist()+q.tolist())
        self.placement['yaw_offset'] = yaw
        self.move(self.move_to_pose(arm, self.placement['ee_high']))
        self.debug('above_rack')
        self.move(self.move_to_pose(arm, self.placement['ee_low']))
        self.debug('lowered')
        self.move(self.open_gripper(arm))
        self.move(self.move_to_pose(arm, self.placement['ee_high']))
        for _ in range(self.scene_config['settle_steps']):
            self.scene.step()
        self.debug('final')
        if not self.plan_success:
            raise RuntimeError('Placement planning failed')
        return self.outcome()

    def record_events(self):
        obj = self.objects[self.target]
        position = obj.get_pose().p
        other = next(k for k in self.pair if k != self.target)
        inactive = np.linalg.norm(self.objects[other].get_pose().p-self.handoff['objects'][other]['position'])
        self.max_inactive_displacement = max(self.max_inactive_displacement, float(inactive))
        side = 'right' if self.execution_arm == 'left' else 'left'
        inactive_ee = np.linalg.norm(np.array(self.get_arm_pose(side)[:3])-self.handoff[side+'_ee'][:3])
        self.max_inactive_ee_displacement = max(self.max_inactive_ee_displacement, float(inactive_ee))
        self.support_contact = bool(self.check_actors_contact(self.target, 'rack'))
        self.xy_error = float(np.linalg.norm(position[:2]-getattr(self, 'placement_xy', self.scene_config['rack_xy'])))
        self.upright = float(obj.get_pose().to_transformation_matrix()[2, 1])
        opened = self.is_left_gripper_open() if self.execution_arm == 'left' else self.is_right_gripper_open()
        good = opened and self.support_contact and self.xy_error < .025 and self.upright > .94 and np.linalg.norm(position-self.previous_position) < .0002
        self.stable_count = self.stable_count+1 if good else 0
        self.previous_position = position.copy()

    def outcome(self):
        other = next(k for k in self.pair if k != self.target)
        contacts = len(self.get_gripper_actor_contact_position(other))
        return dict(success=bool(self.stable_count >= self.scene_config['stable_steps'] and self.max_inactive_displacement < self.scene_config['inactive_tolerance'] and self.max_inactive_ee_displacement < .003 and contacts > 0),
                    stable_steps=self.stable_count, support_contact=getattr(self, 'support_contact', False),
                    xy_error_m=getattr(self, 'xy_error', None), upright=getattr(self, 'upright', None),
                    inactive_max_displacement_m=self.max_inactive_displacement,
                    inactive_ee_max_displacement_m=self.max_inactive_ee_displacement,
                    inactive_gripper_contact_points=contacts)

    def check_success(self):
        return bool(self.tracking and self.outcome()['success'])

    def close_env(self, clear_cache=False):
        self.tracking = False
        self.video_callback = None
        if hasattr(self, '_native_step'):
            self.scene.step = self._native_step
        return super().close_env(clear_cache=clear_cache)
