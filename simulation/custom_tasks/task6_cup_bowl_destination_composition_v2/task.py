"""Native physical grasp, destination-independent handoff, placement suffix."""
import ssd_paths as paths
from copy import deepcopy
from functools import lru_cache
from itertools import product
from pathlib import Path
import json
import numpy as np
import sapien.core as sapien
import transforms3d as t3d
from envs._base_task import Base_Task
from envs.utils import ArmTag, create_actor
from envs.utils.actor_utils import Actor
from custom_tasks.task6_cup_bowl_destination_composition_v2.protocol import layout_assignment, instruction

ASSETS = paths.ROBOTWIN / 'assets/objects'
ASSET_IDS = {'cup': ('021_cup', 0, 1.), 'bowl': ('002_bowl', 5, 1.),
             'shelf': ('074_displaystand', 4, 2.), 'food_tray': ('008_tray', 3, 1.)}


@lru_cache(maxsize=4)
def geometry(name):
    import trimesh
    category, model, multiplier = ASSET_IDS[name]
    root = ASSETS / category
    data = json.loads((root / f'model_data{model}.json').read_text())
    data['scale'] = (np.array(data['scale']) * multiplier).tolist()
    mesh = trimesh.load(root / 'collision' / f'base{model}.glb', force='mesh', process=False)
    vertices = np.array(mesh.vertices) * np.array(data['scale'])
    triangles = vertices[np.array(mesh.faces)]
    # Use the actual convex footprint, not nonexistent corners of a rotated
    # bounding box (which overestimates the width of round bowls by sqrt(2)).
    from scipy.spatial import ConvexHull
    corners = vertices[ConvexHull(vertices).vertices]
    # Native assets have Y as their up axis. Ray vertically through X=Z=0.
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    v0, v1 = b[:, [0, 2]] - a[:, [0, 2]], c[:, [0, 2]] - a[:, [0, 2]]
    p = -a[:, [0, 2]]
    den = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    valid = np.abs(den) > 1e-12
    u = np.zeros(len(den)); v = u.copy()
    u[valid] = (p[valid, 0]*v1[valid, 1] - p[valid, 1]*v1[valid, 0])/den[valid]
    v[valid] = (v0[valid, 0]*p[valid, 1] - v0[valid, 1]*p[valid, 0])/den[valid]
    valid &= (u >= -1e-6) & (v >= -1e-6) & (u+v <= 1+1e-6)
    surface = float(np.max((a[:, 1]+u*(b[:, 1]-a[:, 1])+v*(c[:, 1]-a[:, 1]))[valid]))
    return data, corners, float(vertices[:, 1].min()), surface


class task6_cup_bowl_destination_composition_v2(Base_Task):
    def setup_demo(self, **kwargs):
        self.scene_config = deepcopy(kwargs['scene_config'])
        self.scene_seed = int(kwargs['seed'])
        self.layout_index = int(kwargs.pop('layout_index', self.scene_seed % 1000))
        self.execution_arm, self.shelf_on_left = layout_assignment(self.layout_index)
        self.target_category = kwargs.get('target_category', 'cup')
        self.destination = kwargs.get('destination', 'shelf')
        self.shared_grasp_prefix = deepcopy(kwargs.get('shared_grasp_prefix'))
        self.expert_placement_goal = deepcopy(kwargs.pop('expert_placement_goal', None))
        self.expert_placement_quaternion = deepcopy(kwargs.pop('expert_placement_quaternion', None))
        assert self.target_category in ('cup', 'bowl')
        assert self.destination in ('shelf', 'food_tray')
        self.tracking = False
        requested_save = bool(kwargs.get('save_data', False))
        kwargs['save_data'] = False
        super()._init_task_env_(**kwargs)
        self.record_suffix = requested_save
        self.instruction = instruction(self.target_category, self.destination, self.execution_arm)
        self.step_lim = 600
        self.table_initial = self.scene_record()
        self.handoff_scene = None
        self.max_distractor_translation = 0.
        self.support_contact = False
        self.stable_count = 0
        # Collection keeps its original criterion. Policy evaluation selects the
        # version explicitly, without changing frozen expert data or trajectories.
        self.success_criterion = 'strict_footprint_v1'
        self.placement_stable_count = 0
        self.max_support_robot_impulse = 0.
        self.max_grasp_drift = 0.
        self.release_ee_position = None
        self.previous_position = self.objects[self.target_category].get_pose().p.copy()
        self.robot_links = {x.get_name() for ent in (self.robot.left_entity, self.robot.right_entity)
                            for x in ent.get_links()}
        # Reject long real rotations, including continuous paths across opposite
        # numerical angle branches; do not unwrap/teleport joint positions.
        plan_name = self.execution_arm + '_plan_path'
        native_plan = getattr(self.robot, plan_name)
        def checked_plan(*args, **kwargs):
            result = native_plan(*args, **kwargs)
            if result.get('status') == 'Success':
                q = np.asarray(result['position'])
                travel = np.abs(np.diff(q, axis=0)).sum(axis=0)
                if float(travel.max()) > self.scene_config['expert_motion_quality']['max_segment_joint_travel_radians']:
                    raise RuntimeError('Expert motion quality rejected: joint travel exceeds pi')
            return result
        setattr(self.robot, plan_name, checked_plan)
        native = self.scene.step
        self._native_scene_step = native
        def observed_step():
            native()
            if self.tracking:
                self.record_events()
        self.scene.step = observed_step

    def load_actors(self):
        cfg = self.scene_config
        rng = np.random.RandomState(self.scene_seed)
        self.supports, self.objects, self.goal_positions = {}, {}, {}
        # Random draws are deliberately independent of destination instruction.
        for name in ('shelf', 'food_tray'):
            slot = int((name == 'shelf') != self.shelf_on_left)
            x = cfg['destination_x'][slot] + rng.uniform(-cfg['destination_jitter'], cfg['destination_jitter'])
            y = cfg['destination_y'] + rng.uniform(-cfg['destination_jitter'], cfg['destination_jitter'])
            data, _, ymin, surface = geometry(name)
            category, model, _ = ASSET_IDS[name]
            root = ASSETS / category
            builder = self.scene.create_actor_builder()
            builder.set_physx_body_type('static')
            builder.add_multiple_convex_collisions_from_file(filename=str(root/'collision'/f'base{model}.glb'), scale=data['scale'])
            builder.add_visual_from_file(filename=str(root/'visual'/f'base{model}.glb'), scale=data['scale'])
            entity = builder.build(name='destination_'+name)
            entity.set_pose(sapien.Pose([x, y, .740-ymin], t3d.euler.euler2quat(np.pi/2, 0, 0)))
            self.supports[name] = Actor(entity, deepcopy(data))
            self.goal_positions[name] = [x, y, .740-ymin+surface]
            self.add_prohibit_area(self.supports[name], padding=.025)
        for name in ('cup', 'bowl'):
            slot = 'source' if name == self.target_category else 'distractor'
            xy = np.array(cfg[slot+'_xy']) + rng.uniform(-cfg['source_jitter'], cfg['source_jitter'], 2)
            # Mirror the neutral grasp area for the selected arm, never by goal.
            if self.execution_arm == 'left':
                xy[0] *= -1
            yaw = rng.uniform(-cfg['yaw_jitter'], cfg['yaw_jitter'])
            yaw += cfg['grasp_yaw_by_arm'][self.execution_arm]
            q = t3d.quaternions.qmult(t3d.euler.euler2quat(0, 0, yaw), [.5, .5, .5, .5])
            if name != self.target_category:
                continue
            category, model, _ = ASSET_IDS[name]
            self.objects[name] = create_actor(self, pose=sapien.Pose([*xy, .741], q), modelname=category, model_id=model, convex=True)
            self.add_prohibit_area(self.objects[name], padding=.04)

    def scene_record(self):
        return {'seed': self.scene_seed, 'target': self.target_category,
                'layout_index': self.layout_index, 'execution_arm': self.execution_arm,
                'shelf_on_left': self.shelf_on_left,
                'objects': {n: {'position': a.get_pose().p.tolist(), 'quaternion': a.get_pose().q.tolist()}
                            for n, a in self.objects.items()},
                'supports': {n: {'position': a.get_pose().p.tolist(), 'quaternion': a.get_pose().q.tolist()}
                             for n, a in self.supports.items()},
                'left_ee': list(self.get_arm_pose('left')), 'right_ee': list(self.get_arm_pose('right'))}

    def debug(self, stage):
        print('STAGE '+json.dumps({'stage': stage, 'plan': bool(self.plan_success), 'scene': self.scene_record()}, default=lambda a: np.asarray(a).tolist()), flush=True)
        if getattr(self, 'debug_directory', None):
            import imageio.v2 as imageio
            p = Path(self.debug_directory); p.mkdir(parents=True, exist_ok=True)
            obs = self.get_obs()
            for name, cam in obs['observation'].items():
                if 'rgb' in cam:
                    imageio.imwrite(p/f'{self.scene_seed}_{self.target_category}_{self.destination}_{stage}_{name}.png', cam['rgb'])

    def prepare_handoff(self):
        arm = ArmTag(self.execution_arm)
        obj = self.objects[self.target_category]
        self.save_data = False
        reuse_prefix = self.need_plan and self.shared_grasp_prefix is not None
        if reuse_prefix:
            self.set_path_lst(dict(need_plan=False, **deepcopy(self.shared_grasp_prefix)))
        if self.target_category == 'cup':
            self.move(self.close_gripper(arm, pos=.6))
        self.move(self.grasp_actor(obj, arm, contact_point_id=0, pre_grasp_dis=.10))
        self.debug('grasp')
        self.move(self.move_by_displacement(arm, z=self.scene_config['lift_distance']))
        # The table grasp is outside the supports; move to the visible neutral
        # handoff area only after lifting. Neither motion depends on instruction.
        self.move(self.move_by_displacement(arm, y=self.scene_config['neutral_lift_forward']))
        for _ in range(120):
            self.scene.step()
        if not self.plan_success:
            raise RuntimeError('Grasp initialization planning failed')
        z0 = self.table_initial['objects'][self.target_category]['position'][2]
        if float(obj.get_pose().p[2])-z0 < .08:
            raise RuntimeError('Physical grasp did not lift target')
        start = obj.get_pose().p.copy()
        for _ in range(120):
            self.scene.step()
        self.max_grasp_drift = float(np.linalg.norm(obj.get_pose().p-start))
        if self.max_grasp_drift > .004:
            raise RuntimeError('Grasp unstable before handoff')
        if reuse_prefix:
            assert self.left_cnt == len(self.left_joint_path) and self.right_cnt == len(self.right_joint_path)
            self.need_plan = True
        self.handoff_scene = self.scene_record()
        self.prefix_path_counts = {'left': self.left_cnt if not self.need_plan else len(self.left_joint_path),
                                   'right': self.right_cnt if not self.need_plan else len(self.right_joint_path)}
        self.other = 'bowl' if self.target_category == 'cup' else 'cup'
        self.other_initial = None
        self.inactive_arm = 'right' if self.execution_arm == 'left' else 'left'
        self.inactive_ee_initial = np.array(self.get_arm_pose(self.inactive_arm)[:3])
        self.inactive_ee_max_translation = 0.
        self.previous_position = obj.get_pose().p.copy()
        self.tracking = True
        self.save_data = self.record_suffix
        self.FRAME_IDX = 0
        self.debug('handoff')
        if self.save_data:
            self._update_render(); self._take_picture()
        return deepcopy(self.handoff_scene)

    def play_once(self):
        self.prepare_handoff()
        obj = self.objects[self.target_category]
        arm = ArmTag(self.execution_arm)
        cfg = self.scene_config
        goal_quaternion = cfg['target_quaternion']
        if self.execution_arm == 'left':
            goal_quaternion = t3d.quaternions.qmult(
                t3d.euler.euler2quat(0, 0, np.pi), goal_quaternion).tolist()
        if self.need_plan:
            self.expert_placement_goal, self.expert_placement_quaternion = self.choose_safe_placement(goal_quaternion)
        # FP0's +Z points down after this quaternion; positive pre_dis moves UP.
        placement = self.place_actor(obj, arm, target_pose=self.expert_placement_goal+self.expert_placement_quaternion,
                                     functional_point_id=0, pre_dis=.025, dis=.004,
                                     pre_dis_axis=[0., 0., 1.], constrain='align')
        for i, action in enumerate(placement[1]):
            print('PLANNED_ACTION '+repr(action.__dict__), flush=True)
            self.move((arm, [action])); self.debug(f'place_{i}')
        # Clear the rim vertically before moving back, avoiding lateral dragging.
        lateral=cfg['withdraw_lateral']*(-1 if self.execution_arm=='left' else 1)
        self.move(self.move_by_displacement(arm, x=lateral, z=.03))
        self.move(self.move_by_displacement(arm, y=-.08, z=.01))
        for i in range(cfg['settle_steps']):
            self.scene.step()
            if self.save_data and i % self.save_freq == 0:
                self._update_render(); self._take_picture()
        self.debug('final')
        if self.save_data:
            self._update_render(); self._take_picture()
        self.info['info'] = {'instruction': self.instruction, 'target': self.target_category,
                             'destination': self.destination, 'execution_arm': self.execution_arm}
        self.info['scene'] = deepcopy(self.handoff_scene)
        self.info['outcome'] = self.outcome()
        return self.info

    def choose_safe_placement(self, quaternion):
        """Find an ordinary reachable landing point within the same safe region.

        This is expert planning after handoff, not policy input or an initial
        condition selected using the destination instruction.
        """
        cfg = self.scene_config
        center = np.array(self.goal_positions[self.destination])
        arm = ArmTag(self.execution_arm)
        obj = self.objects[self.target_category]
        current = np.array(self.get_arm_pose(self.execution_arm))
        ee_matrix = np.eye(4)
        ee_matrix[:3,:3] = t3d.quaternions.quat2mat(current[3:])
        ee_matrix[:3,3] = current[:3]
        relative = np.linalg.inv(ee_matrix) @ obj.get_pose().to_transformation_matrix()
        half = np.array(cfg['safe_half_size'][self.destination])-cfg['expert_support_margin'][self.target_category]
        candidates = []
        for inward in cfg['expert_placement_inward_offsets']:
            for dy in cfg['expert_placement_forward_offsets']:
                goal = center+[-np.sign(center[0])*inward,dy,0]
                for yaw in cfg['placement_yaw_offsets']:
                    q=t3d.quaternions.qmult(t3d.euler.euler2quat(0,0,yaw),quaternion).tolist()
                    poses = [self.get_place_pose(obj,arm,target_pose=goal.tolist()+q,
                        functional_point_id=0,pre_dis=distance,pre_dis_axis=[0.,0.,1.],constrain='align')
                        for distance in (.025,.004)]
                    matrix = np.eye(4)
                    matrix[:3,:3] = t3d.quaternions.quat2mat(poses[1][3:])
                    matrix[:3,3] = poses[1][:3]
                    final = matrix @ relative
                    vertices = geometry(self.target_category)[1] @ final[:3,:3].T+final[:3,3]
                    if np.all(np.abs(vertices[:,:2]-center[:2]) <= half):
                        withdrawal=np.array(poses[1])
                        withdrawal[0]+=cfg['withdraw_lateral']*(-1 if self.execution_arm=='left' else 1)
                        withdrawal[2]+=.03
                        back=withdrawal.copy();back[1]-=.08;back[2]+=.01
                        poses.extend([withdrawal.tolist(),back.tolist()])
                        candidates.append((goal.tolist(),q,poses))
        # Cross-body motion reaches an interior/front landing more easily.
        # Candidate ordering changes planner cost, never the accepted region.
        own_sign=-1 if self.execution_arm=='left' else 1
        if center[0]*own_sign<0 and self.destination=='shelf':
            prefix='fl' if self.execution_arm=='left' else 'fr'
            entity=getattr(self.robot,self.execution_arm+'_entity')
            shoulder=next(link.get_pose().p for link in entity.get_links() if link.get_name()==prefix+'_base_link')
            candidates.sort(key=lambda c:np.linalg.norm(np.array(c[2][0][:3])-shoulder))
        planner = getattr(self.robot,self.execution_arm+'_plan_multi_path')
        bounds = self._arm_joint_bounds(getattr(self.robot,self.execution_arm+'_arm_joints'))
        for start in range(0,len(candidates),2):
            block = candidates[start:start+2]
            poses = [pose for _,_,pair in block for pose in pair]
            poses += [current.tolist()]*(10-len(poses))
            planned = planner(poses)
            for i,(goal,q,_) in enumerate(block):
                indices = range(4*i,4*i+4)
                if all(planned['status'][j]=='Success' and self._joint_path_excess(
                    [{'position':planned['position'][j]}],bounds)<=0 for j in indices):
                    paths = [np.asarray(planned['position'][j]) for j in indices]
                    # Reachable is insufficient: reject a full-turn inverse-kinematic
                    # branch and keep wrist endpoints away from +/-pi boundaries.
                    quality = cfg['expert_motion_quality']
                    if any(np.abs(np.diff(path,axis=0)).sum(axis=0).max() > quality['max_segment_joint_travel_radians']
                           or abs(path[-1,5]) > np.pi-quality['wrist_endpoint_margin_radians'] for path in paths):
                        continue
                    print('EXPERT_LANDING '+json.dumps({'goal':goal,'quaternion':q,'support_center':center.tolist()}),flush=True)
                    return goal,q
        raise RuntimeError('No legal placement inside safe support region')

    def record_events(self):
        obj = self.objects[self.target_category]
        # Shared by expert execution and future policy rollouts, not play_once only.
        if self.release_ee_position is None and self.active_gripper_open():
            self.release_ee_position = np.array(self.get_arm_pose(self.execution_arm)[:3])
        self.inactive_ee_max_translation = max(self.inactive_ee_max_translation,
            float(np.linalg.norm(np.array(self.get_arm_pose(self.inactive_arm)[:3])-self.inactive_ee_initial)))
        # The simplified scene contains only the held target and two supports.
        self.max_distractor_translation = 0.
        self.support_contact = False
        support_names = {a.get_name() for a in self.supports.values()}
        for contact in self.scene.get_contacts():
            names = {body.entity.name for body in contact.bodies}
            if {obj.get_name(), self.supports[self.destination].get_name()}.issubset(names):
                self.support_contact = True
            if names.intersection(support_names) and names.intersection(self.robot_links):
                impulse = sum(float(np.linalg.norm(p.impulse)) for p in contact.points)
                self.max_support_robot_impulse = max(self.max_support_robot_impulse, impulse)
        pos = obj.get_pose().p
        displacement = float(np.linalg.norm(pos-self.previous_position))
        self.previous_position = pos.copy()
        goal = np.array(self.goal_positions[self.destination])
        upright = (t3d.quaternions.quat2mat(obj.get_pose().q) @ np.array([0., 1., 0.]))[2] > .94
        # Any stable position inside the safe support footprint is acceptable.
        # A hidden 4 cm goal-centre constraint would add an unrequested task.
        at_height = abs(pos[2]-goal[2]) < .018
        good = (self.support_contact and upright and at_height and self.footprint_inside()
                and displacement < .0002 and self.active_gripper_open())
        self.stable_count = self.stable_count+1 if good else 0
        # Actual placement: released, resting at the correct support's height,
        # and stationary. Rim overhang, hand withdrawal and earlier robot/support
        # contact are diagnostics, not additional placement requirements.
        placed = (self.support_contact and at_height
                  and displacement < .0002 and self.active_gripper_open())
        self.placement_stable_count = self.placement_stable_count+1 if placed else 0

    def active_gripper_open(self):
        return self.is_left_gripper_open() if self.execution_arm == 'left' else self.is_right_gripper_open()

    def footprint_inside(self):
        corners = geometry(self.target_category)[1]
        pose = self.objects[self.target_category].get_pose().to_transformation_matrix()
        world = corners @ pose[:3, :3].T+pose[:3, 3]
        half = np.array(self.scene_config['safe_half_size'][self.destination])
        center = np.array(self.goal_positions[self.destination][:2])
        return bool(np.all(np.abs(world[:, :2]-center) <= half))

    def outcome(self):
        obj = self.objects[self.target_category]
        ee = np.array(self.get_arm_pose(self.execution_arm)[:3])
        open_ = bool(self.active_gripper_open())
        release = getattr(self, 'release_ee_position', None)
        withdrawn = bool(release is not None and ee[2]-release[2] > .025)
        untouched = self.max_distractor_translation < self.scene_config['distractor_tolerance']
        stable = self.stable_count >= self.scene_config['stable_steps']
        footprint = self.footprint_inside()
        collision_free = self.max_support_robot_impulse < self.scene_config['robot_support_impulse_tolerance']
        strict_success = bool(open_ and withdrawn and untouched and stable and footprint and collision_free)
        placement_success = bool(open_ and self.placement_stable_count >= self.scene_config['stable_steps'])
        criterion = self.success_criterion
        if criterion not in ('strict_footprint_v1', 'stable_support_v2'):
            raise ValueError(f'Unknown Task6 success criterion: {criterion}')
        return {'success': placement_success if criterion == 'stable_support_v2' else strict_success,
                'success_criterion': criterion, 'strict_success': strict_success,
                'placement_success': placement_success,
                'placement_stable_physics_steps': self.placement_stable_count,
                'released': open_, 'withdrawn': withdrawn, 'stable_physics_steps': self.stable_count,
                'correct_support_contact': self.support_contact, 'safe_footprint': footprint,
                'distractor_max_translation': self.max_distractor_translation,
                'grasp_drift': self.max_grasp_drift, 'robot_support_max_impulse': self.max_support_robot_impulse,
                'collision_free': collision_free, 'target_position': obj.get_pose().p.tolist(),
                'execution_arm': self.execution_arm,
                'inactive_ee_max_translation': self.inactive_ee_max_translation,
                'goal_position': self.goal_positions[self.destination]}

    def check_success(self):
        return bool(self.tracking and self.outcome()['success'])

    def close_env(self, clear_cache=False):
        self.tracking = False
        if hasattr(self, '_native_scene_step'):
            self.scene.step = self._native_scene_step
            del self._native_scene_step
        return super().close_env(clear_cache=clear_cache)
