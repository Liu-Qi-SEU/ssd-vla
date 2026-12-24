"""Both objects always visible; only the language-selected target is moved."""
from copy import deepcopy
import hashlib
import json

import numpy as np
import sapien.core as sapien
import transforms3d as t3d

from envs._base_task import Base_Task
from envs.utils import ArmTag, create_actor, create_box


class cup_bowl_shelf(Base_Task):
    def setup_demo(self, **kwargs):
        if 'scene_config' not in kwargs:
            from pathlib import Path
            import yaml
            kwargs['scene_config'] = yaml.safe_load((Path(__file__).parent / 'config.yaml').read_text())['scene']
        self.scene_config = deepcopy(kwargs['scene_config'])
        self.scene_seed = int(kwargs.get('seed', 0))
        self.target_category = str(kwargs.get('target_category', 'cup'))
        if self.target_category not in ('cup', 'bowl'):
            raise ValueError('target_category must be cup or bowl')
        self.tracking = False
        super()._init_task_env_(**kwargs)
        self.initial_poses = {n: self.objects[n].get_pose().p.copy() for n in self.objects}
        self.initial_quaternions = {n: self.objects[n].get_pose().q.copy() for n in self.objects}
        self.lifted_objects = []
        self.max_displacement = {n: 0.0 for n in self.objects}
        self.shelf_robot_impulse = 0.0
        self.shelf_robot_contact_links = set()
        self.stable_count = 0
        self.previous_target_position = self.objects[self.target_category].get_pose().p.copy()
        self.shelf_names = {part.get_name() for part in self.shelf_parts}
        self.robot_link_names = {link.get_name() for entity in (self.robot.left_entity, self.robot.right_entity)
                                 for link in entity.get_links()}
        self.support_contact = False
        self.tracking = True
        self.instruction = f'Place the {self.target_category} on the shelf.'
        self.step_lim = 600
        self.initial_scene = self.scene_record()
        # Instance-scoped tap of the native physics step, preserving native
        # simulation and controller APIs while observing every physics step.
        native_step = self.scene.step
        self._native_scene_step = native_step
        def observed_step():
            native_step()
            self.record_events(physics_step=True)
        self.scene.step = observed_step

    def load_actors(self):
        cfg = self.scene_config
        rng = np.random.RandomState(self.scene_seed)
        self.cup_on_left = self.scene_seed % 2 == 0
        slot = {'cup': 0 if self.cup_on_left else 1, 'bowl': 1 if self.cup_on_left else 0}
        self.objects = {}
        for name, category, model_id in [('cup', '021_cup', cfg['cup_model_id']),
                                         ('bowl', '002_bowl', cfg['bowl_model_id'])]:
            x = cfg['source_x'][slot[name]] + rng.uniform(-cfg['position_jitter'], cfg['position_jitter'])
            y = cfg['source_y'] + rng.uniform(-cfg['position_jitter'], cfg['position_jitter'])
            yaw = rng.uniform(-cfg['yaw_jitter'], cfg['yaw_jitter'])
            q = t3d.quaternions.qmult(t3d.euler.euler2quat(0, 0, yaw), [0.5, 0.5, 0.5, 0.5])
            actor = create_actor(self, pose=sapien.Pose([x, y, 0.741], q),
                                 modelname=category, model_id=int(model_id), convex=True)
            if actor is None:
                raise RuntimeError(f'Failed to create {name}')
            self.objects[name] = actor
            self.add_prohibit_area(actor, padding=0.06)
        # The reviewed bookcase mesh only has ~18 cm clearance at table scale;
        # it blocks the native ALOHA wrist. Build an explicit two-level shelf
        # through RoboTwin's native rigid-box helper, with 40 cm clear opening.
        x, y = cfg['shelf_x'], cfg['shelf_y']
        w, d, t = cfg['shelf_width'], cfg['shelf_depth'], cfg['shelf_board_thickness']
        floor, ceiling = cfg['shelf_surface_z'], cfg['shelf_surface_z'] + cfg['shelf_clearance']
        self.shelf_parts = []
        def part(name, position, half_size):
            actor = create_box(self, sapien.Pose(position), half_size=half_size,
                               color=[0.25, 0.65, 0.70], is_static=True, name='task_shelf_' + name)
            self.shelf_parts.append(actor)
            return actor
        self.shelf = part('lower_deck', [x, y, floor - t / 2], [w / 2, d / 2, t / 2])
        part('upper_deck', [x, y, ceiling + t / 2], [w / 2, d / 2, t / 2])
        for label, sx in [('left', x - w / 2 + t / 2), ('right', x + w / 2 - t / 2)]:
            part(label + '_side', [sx, y, (0.74 + ceiling) / 2], [t / 2, d / 2, (ceiling - 0.74) / 2])
        part('back', [x, y + d / 2 - t / 2, (floor + ceiling) / 2],
             [w / 2, t / 2, (ceiling - floor) / 2])
        self.prohibited_area.append([x - w / 2 - .02, y - d / 2 - .02,
                                     x + w / 2 + .02, y + d / 2 + .02])

    def scene_record(self):
        record = {'scene_seed': self.scene_seed, 'cup_on_left': self.cup_on_left,
                  'objects': {n: {'position': a.get_pose().p.tolist(), 'quaternion': a.get_pose().q.tolist()}
                              for n, a in self.objects.items()},
                  'shelf': {'position': self.shelf.get_pose().p.tolist(), 'quaternion': self.shelf.get_pose().q.tolist()},
                  'left_ee': self.get_arm_pose('left'), 'right_ee': self.get_arm_pose('right'),
                  'target_xyz': list(self.scene_config['target_xyz'])}
        record['shelf_geometry'] = {key: value for key, value in self.scene_config.items() if key.startswith('shelf_')}
        canonical = json.dumps(record, sort_keys=True, default=lambda x: np.asarray(x).tolist())
        record['state_sha256'] = hashlib.sha256(canonical.encode()).hexdigest()
        return record

    def record_events(self, physics_step=False):
        if not self.tracking:
            return
        for name, actor in self.objects.items():
            delta = actor.get_pose().p - self.initial_poses[name]
            self.max_displacement[name] = max(self.max_displacement[name], float(np.linalg.norm(delta)))
            if delta[2] > self.scene_config['lift_threshold'] and name not in self.lifted_objects:
                self.lifted_objects.append(name)
        self.support_contact = False
        for contact in self.scene.get_contacts():
            names = {body.entity.name for body in contact.bodies}
            if not names.intersection(self.shelf_names):
                continue
            if self.objects[self.target_category].get_name() in names and self.shelf.get_name() in names:
                self.support_contact = True
            robot_links = names.intersection(self.robot_link_names)
            if robot_links:
                impulse = sum(float(np.linalg.norm(point.impulse)) for point in contact.points)
                self.shelf_robot_impulse = max(self.shelf_robot_impulse, impulse)
                if impulse > self.scene_config['shelf_robot_impulse_tolerance']:
                    self.shelf_robot_contact_links.update(robot_links)
        if not physics_step:
            return
        target = self.objects[self.target_category]
        delta = float(np.linalg.norm(target.get_pose().p - self.previous_target_position))
        self.previous_target_position = target.get_pose().p.copy()
        fp = target.get_functional_point(0, 'pose').p
        cfg = self.scene_config
        at_goal = np.linalg.norm(fp[:2] - np.array(cfg['target_xyz'])[:2]) < cfg['target_xy_tolerance']
        at_goal &= abs(fp[2] - cfg['target_xyz'][2]) < cfg['target_height_tolerance']
        self.stable_count = self.stable_count + 1 if (at_goal and self.support_contact and delta < 0.0002
                            and self.is_right_gripper_open()) else 0

    def close_env(self, clear_cache=False):
        self.tracking = False
        if hasattr(self, '_native_scene_step'):
            self.scene.step = self._native_scene_step
            del self._native_scene_step
        self._closed_scenes = getattr(self, '_closed_scenes', 0) + 1
        return super().close_env(clear_cache=clear_cache or self._closed_scenes % 10 == 0)

    def set_instruction(self, instruction=None):
        # Exact manifest commands also set the ground-truth target for native
        # closed-loop evaluators that assign language after setup_demo().
        import re
        match = re.fullmatch(r'Place the (cup|bowl) on the shelf\.', str(instruction).strip())
        if not match:
            raise ValueError('Use one of the two exact commands in the task manifest')
        self.target_category = match.group(1)
        self.instruction = str(instruction).strip()
        self.stable_count = 0
        if hasattr(self, 'objects'):
            self.previous_target_position = self.objects[self.target_category].get_pose().p.copy()

    def _update_render(self):
        super()._update_render()
        self.record_events()

    def move(self, *args, **kwargs):
        result = super().move(*args, **kwargs)
        self.record_events()
        return result

    def play_once(self):
        cfg = self.scene_config
        obj = self.objects[self.target_category]
        arm = ArmTag(cfg['arm'])
        if self.target_category == 'cup':
            self.move(self.close_gripper(arm, pos=0.6))
        self.move(self.grasp_actor(obj, arm, contact_point_id=0, pre_grasp_dis=0.10))
        self.debug_stage('grasp')
        self.move(self.move_by_displacement(arm, z=0.11))
        self.debug_stage('lift')
        placement = self.place_actor(obj, arm, target_pose=list(cfg['target_xyz']) + list(cfg['target_quaternion']),
                                   functional_point_id=0, pre_dis=0.13, dis=0.004,
                                   pre_dis_axis=[1.0, 0.0, 0.0], constrain='free')
        for index, action in enumerate(placement[1]):
            self.move((arm, [action]))
            self.debug_stage(f'place_{index}')
        # The grasp is top-down: clear the object's rim vertically before
        # withdrawing through the opening, otherwise open fingers drag it out.
        self.move(self.move_by_displacement(arm, z=0.03))
        self.debug_stage('retreat_lift')
        for _ in range(int(cfg['settle_steps'])):
            self.scene.step()
        if self.save_data:
            self._update_render()
            self._take_picture()
        self.info['info'] = {'target': self.target_category, 'instruction': self.instruction}
        self.info['scene'] = deepcopy(self.initial_scene)
        self.info['outcome'] = self.outcome()
        return self.info

    def debug_stage(self, stage):
        if not getattr(self, 'debug_directory', None):
            return
        import imageio.v2 as imageio
        from pathlib import Path
        print('EXPERT_STAGE ' + json.dumps({'target': self.target_category, 'stage': stage,
              'positions': {n: a.get_pose().p.tolist() for n, a in self.objects.items()},
              'right_ee': self.get_arm_pose('right')}, default=lambda x: np.asarray(x).tolist()), flush=True)
        obs = self.get_obs()
        imageio.imwrite(Path(self.debug_directory) / f'{self.scene_seed}_{self.target_category}_{stage}.png',
                        obs['observation']['head_camera']['rgb'])

    def outcome(self):
        self.record_events()
        cfg = self.scene_config
        target = self.objects[self.target_category]
        other = 'bowl' if self.target_category == 'cup' else 'cup'
        fp = target.get_functional_point(0, 'pose').p
        desired = np.asarray(cfg['target_xyz'])
        horizontal = float(np.linalg.norm(fp[:2] - desired[:2]))
        height_error = float(abs(fp[2] - desired[2]))
        up = t3d.quaternions.quat2mat(target.get_pose().q) @ np.array([0., 1., 0.])
        non_target_motion = float(np.linalg.norm(self.objects[other].get_pose().p - self.initial_poses[other]))
        placed = horizontal < cfg['target_xy_tolerance'] and height_error < cfg['target_height_tolerance'] and up[2] > 0.94
        untouched = (self.max_displacement[other] < cfg['distractor_translation_tolerance']
                     and other not in self.lifted_objects)
        gripper_open = self.is_right_gripper_open() and self.is_left_gripper_open()
        stable = self.stable_count >= cfg['stable_steps']
        collision_free = self.shelf_robot_impulse <= cfg['shelf_robot_impulse_tolerance']
        return {'target': self.target_category, 'placed': bool(placed), 'distractor_untouched': bool(untouched),
                'horizontal_error': horizontal, 'height_error': height_error,
                'distractor_translation': non_target_motion, 'lifted_objects': list(self.lifted_objects),
                'distractor_max_translation': self.max_displacement[other],
                'first_lift_correct': bool(self.lifted_objects and self.lifted_objects[0] == self.target_category),
                'grippers_open': bool(gripper_open),
                'support_contact': self.support_contact, 'stable_physics_steps': self.stable_count,
                'shelf_robot_max_impulse': self.shelf_robot_impulse,
                'shelf_robot_contact_links': sorted(self.shelf_robot_contact_links),
                'success': bool(placed and untouched and gripper_open and stable and collision_free
                                and self.target_category in self.lifted_objects)}

    def check_success(self):
        if not hasattr(self, 'initial_poses') or not self.tracking:
            return False
        return self.outcome()['success']
