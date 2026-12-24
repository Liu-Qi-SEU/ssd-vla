"""Policy evaluation scene matching the accepted Mug demonstrations.

Scene and visual/physical geometry are taken from the frozen expert generator
2026-12-06/mug_rebuild_bigger_yaw/source/worker_adaptive.py. No expert motion,
planner status, or expert-action success field is read for policy success.
"""
import json
from pathlib import Path

import numpy as np
import sapien.core as sapien
import transforms3d as t3d
from envs._base_task import Base_Task
from envs.utils.actor_utils import Actor
from custom_tasks.pick_mug_bottle_prior_shift.protocol import EVAL_INSTRUCTION


class pick_mug_bottle_prior_shift(Base_Task):
    def setup_demo(self, **kwargs):
        self.side = kwargs.pop('side', 'left')
        self.kind = kwargs.pop('kind', 'mug')
        self.asset_root = Path(kwargs.pop('asset_root')).resolve()
        if self.side not in ('left', 'right') or self.kind != 'mug':
            raise ValueError('This frozen held-out evaluation evaluates Mug, left or right')
        self.sign = -1 if self.side == 'left' else 1
        self.rng = np.random.RandomState(int(kwargs['seed']))
        super()._init_task_env_(**kwargs)
        self.set_instruction(EVAL_INSTRUCTION)
        pose = self.target.get_pose()
        self.initial_z = float(pose.p[2])
        self.initial_pose = pose.p.tolist() + pose.q.tolist()

    def load_actors(self):
        xy = [self.sign * .20 + self.rng.uniform(-.003, .003),
              -.10 + self.rng.uniform(-.003, .003)]
        builder = self.scene.create_actor_builder()
        material = self.scene.create_physical_material(1.0, .9, 0)
        builder.add_box_collision(half_size=[.034, .034, .003],
                                  pose=sapien.Pose([0, 0, .003]), material=material)
        for a in np.linspace(0, 2 * np.pi, 24, endpoint=False):
            q = t3d.euler.euler2quat(0, 0, a)
            builder.add_box_collision(half_size=[.0035, .0055, .042],
                pose=sapien.Pose([.0375 * np.cos(a), .0375 * np.sin(a), .048], q), material=material)
        for a in np.linspace(-2.4, 2.4, 20):
            x, z = .064 + .029 * np.cos(a), .0486 + .032 * np.sin(a)
            q = t3d.euler.euler2quat(0, -a, 0)
            builder.add_box_collision(half_size=[.006, .007, .0075],
                                      pose=sapien.Pose([x, 0, z], q), material=material)
        builder.add_visual_from_file(filename=str(self.asset_root / 'C01_fixed/visual.glb'))
        entity = builder.build(name='mug')
        self.handle_yaw_center = np.pi + 1.05 if self.side == 'left' else -1.05
        self.handle_yaw = self.handle_yaw_center + self.rng.uniform(-.26, .26)
        entity.set_pose(sapien.Pose([*xy, .741], t3d.euler.euler2quat(0, 0, self.handle_yaw)))
        model = json.loads((self.asset_root / 'neutral_mug/model_data0.json').read_text())
        basis = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0.]])
        points = []
        for degrees in (0, 20, -20, 40, -40, 60, -60, 80, -80, 90, -90):
            angle = np.deg2rad(degrees)
            approach = np.array([0., np.sin(angle), -np.cos(angle)])
            jaw = np.array([1., 0., 0.])
            rotation = np.column_stack([approach, jaw, np.cross(approach, jaw)])
            point = np.eye(4)
            point[:3, :3] = rotation @ basis.T
            point[:3, 3] = [.085, 0, .060]
            points.append(point.tolist())
        model.update(scale=[1, 1, 1], contact_points_pose=points,
                     contact_points_group=[list(range(len(points)))], contact_points_mask=[True])
        self.target = Actor(entity, model, mass=.12)

    def outcome(self):
        lift = float(self.target.get_pose().p[2] - self.initial_z)
        finger_names = {joint.child_link.get_name()
                        for joint, _, _ in getattr(self.robot, self.side + '_gripper')}
        local_from_world = np.linalg.inv(self.target.get_pose().to_transformation_matrix())
        touched = set()
        for contact in self.scene.get_contacts():
            bodies = {body.entity.name for body in contact.bodies}
            if self.target.get_name() not in bodies:
                continue
            fingers = finger_names.intersection(bodies)
            if not fingers:
                continue
            for point in contact.points:
                local = local_from_world @ np.r_[point.position, 1.]
                if local[0] > .042 and np.linalg.norm(point.impulse) > 1e-8:
                    touched.update(fingers)
        # For policy rollouts, evaluate physical outcome; never read plan_success.
        return dict(lift_m=lift, handle_contact_fingers=sorted(touched),
                    success=bool(lift > .04 and len(touched) >= 2))

    def check_success(self):
        return self.outcome()['success']
