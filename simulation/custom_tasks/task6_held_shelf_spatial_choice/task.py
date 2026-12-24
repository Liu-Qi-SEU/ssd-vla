"""Retain C6 grasp/placement physics and change only the destination choice."""
from copy import deepcopy
import numpy as np
import sapien.core as sapien

from envs.utils.actor_utils import Actor
from custom_tasks.task6_held_shelf_asset_replacement.task import ShelfTask
from custom_tasks.task6_held_plate_object_generalization.task import task6_held_plate_object_generalization as PlateTask
from .protocol import instruction, verify_scene, score_outcome


class SpatialShelfTask(ShelfTask):
    def setup_demo(self, **kwargs):
        self.target_side = kwargs.pop('target_side')
        assert self.target_side in ('left', 'right')
        super().setup_demo(**kwargs)
        self.instruction = instruction(self.execution_arm, self.target_side)
        self.support_contact_sides = []
        self.ever_support_contact_sides = set()
        self.first_support_contact_side = None
        self.first_stable_placement_side = None
        self.side_stable_counts = {'left': 0, 'right': 0}
        self.side_max_stable_counts = {'left': 0, 'right': 0}

    def load_actors(self):
        # Reuse the original random draws and Plate asset/grasp configuration.
        # Both static fixtures are hidden until the real grasp is complete.
        super().load_actors()
        for actor in self.supports.values():
            self.scene.remove_actor(actor.actor)
        self.supports, self.goal_positions = {}, {}
        self.spatial_supports, self.shelf_final_poses = {}, {}
        rng = np.random.RandomState(self.scene_seed + 600000)
        cfg = self.scene_config
        for side, sign in [('left', -1), ('right', 1)]:
            center = [sign * float(cfg['two_shelf_center_abs_x']) + rng.uniform(-.004, .004),
                      float(cfg['destination_y']) + rng.uniform(-.004, .004), .740]
            builder = self.scene.create_actor_builder()
            builder.set_physx_body_type('static')
            for part in self.shelf_geometry['boxes']:
                material = self.renderer.create_material()
                material.set_base_color(np.asarray(part['color']) / 255.)
                material.set_roughness(self.shelf_geometry['materials']['roughness'])
                material.set_metallic(self.shelf_geometry['materials']['metallic'])
                pose, half = sapien.Pose(part['center']), np.asarray(part['extents']) / 2
                builder.add_box_collision(pose=pose, half_size=half)
                builder.add_box_visual(pose=pose, half_size=half, material=material)
            entity = builder.build(name='destination_shelf_' + side)
            entity.set_pose(sapien.Pose([center[0], center[1], -10.]))
            actor = Actor(entity, {'scale': [1., 1., 1.]})
            self.spatial_supports[side] = actor
            self.shelf_final_poses[side] = center
            key = 'shelf' if side == self.target_side else 'other_shelf'
            self.supports[key] = actor
            self.goal_positions[key] = [*center[:2], .740 + self.shelf_geometry['upper_support_height']]
            self.add_prohibit_area(actor, padding=.025)
        self.scene_config['safe_half_size'].update(shelf=[.24, .15], other_shelf=[.24, .15])

    def scene_record(self):
        return dict(seed=self.scene_seed, target='plate', layout_index=self.layout_index,
            execution_arm=self.execution_arm,
            objects={n: dict(position=a.get_pose().p.tolist(), quaternion=a.get_pose().q.tolist())
                     for n, a in self.objects.items()},
            supports={'shelf_' + side: dict(position=a.get_pose().p.tolist(), quaternion=a.get_pose().q.tolist())
                      for side, a in self.spatial_supports.items()},
            left_ee=list(self.get_arm_pose('left')), right_ee=list(self.get_arm_pose('right')))

    def prepare_handoff(self):
        # The selected destination does not affect any grasp or settling action.
        PlateTask.prepare_handoff(self)
        self.tracking = False
        obj = self.objects['plate']
        before = obj.get_pose().p.copy()
        for side, actor in self.spatial_supports.items():
            actor.actor.set_pose(sapien.Pose(self.shelf_final_poses[side]))
        for _ in range(125):
            self.scene.step()
        drift = float(np.linalg.norm(obj.get_pose().p - before))
        assert drift <= .004, ('Shelves disturbed held Plate', drift)
        self.max_grasp_drift = max(self.max_grasp_drift, drift)
        self.previous_position = obj.get_pose().p.copy()
        self.inactive_ee_initial = np.asarray(self.get_arm_pose(self.inactive_arm)[:3])
        self.inactive_ee_max_translation = 0.
        self.side_stable_counts = {'left': 0, 'right': 0}
        self.side_max_stable_counts = {'left': 0, 'right': 0}
        self.first_stable_placement_side = self.first_support_contact_side = None
        self.support_contact_sides = []
        self.ever_support_contact_sides = set()
        self.placement_stable_count = self.stable_count = 0
        self.release_ee_position = None
        self.handoff_scene = self.scene_record()
        self.tracking = True
        verify_scene(self.handoff_scene)
        return deepcopy(self.handoff_scene)

    def record_events(self):
        previous = self.previous_position.copy()
        super().record_events()
        obj = self.objects['plate']
        touching = []
        for contact in self.scene.get_contacts():
            names = {body.entity.name for body in contact.bodies}
            for side, support in self.spatial_supports.items():
                if {obj.get_name(), support.get_name()}.issubset(names):
                    touching.append(side)
        self.support_contact_sides = sorted(set(touching))
        self.ever_support_contact_sides.update(touching)
        if self.first_support_contact_side is None and len(self.support_contact_sides) == 1:
            self.first_support_contact_side = self.support_contact_sides[0]
        pos = obj.get_pose().p
        midpoint = (self.shelf_final_poses['left'][0] + self.shelf_final_poses['right'][0]) / 2
        center_side = 'left' if pos[0] < midpoint else 'right' if pos[0] > midpoint else None
        # A plate can bridge the narrow gap and contact both boards. Assign it
        # by its center's half-plane, without a goal-center distance or footprint
        # margin, so one placement cannot satisfy both language targets.
        if center_side != self.target_side:
            self.placement_stable_count = 0
        stationary = float(np.linalg.norm(pos - previous)) < .0002
        for side in ('left', 'right'):
            height = self.shelf_final_poses[side][2] + self.shelf_geometry['upper_support_height']
            placed = (side == center_side and side in touching and abs(pos[2] - height) < .018
                      and stationary and self.active_gripper_open())
            self.side_stable_counts[side] = self.side_stable_counts[side] + 1 if placed else 0
            self.side_max_stable_counts[side] = max(self.side_max_stable_counts[side], self.side_stable_counts[side])
            if self.first_stable_placement_side is None and self.side_stable_counts[side] >= 125:
                self.first_stable_placement_side = side

    def outcome(self):
        result = super().outcome()
        midpoint = (self.shelf_final_poses['left'][0] + self.shelf_final_poses['right'][0]) / 2
        center_x = self.objects['plate'].get_pose().p[0]
        center_side = 'left' if center_x < midpoint else 'right' if center_x > midpoint else None
        result.update(target_side=self.target_side, target_shelf='shelf_' + self.target_side,
            plate_center_side=center_side, shelf_midpoint_x_m=midpoint,
            both_shelves_contact=len(self.support_contact_sides) == 2,
            support_contact_sides=self.support_contact_sides,
            first_support_contact_side=self.first_support_contact_side,
            target_contact_ever=self.target_side in self.ever_support_contact_sides,
            ever_support_contact_sides=sorted(self.ever_support_contact_sides),
            first_stable_placement_side=self.first_stable_placement_side,
            selection_correct=self.first_stable_placement_side == self.target_side,
            selection_definition='first_released_stable125_shelf_ignoring_inactive_arm',
            side_stable_physics_steps=dict(self.side_stable_counts),
            side_max_stable_physics_steps=dict(self.side_max_stable_counts))
        return score_outcome(result)
