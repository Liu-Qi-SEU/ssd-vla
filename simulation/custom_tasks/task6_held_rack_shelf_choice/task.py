"""Original C6 real held Plate, ivory R11 target and native black Shelf."""
from copy import deepcopy
import numpy as np
import sapien.core as sapien
import transforms3d as t3d
from envs.utils.actor_utils import Actor
from custom_tasks.task6_held_rack_object_generalization.task import RackTask
from custom_tasks.task6_held_plate_object_generalization.task import (
    task6_held_plate_object_generalization as PlateTask, geometry, ASSETS, ASSET_IDS)
from .protocol import instruction, verify_scene, CRITERION
from .scoring import score_outcome


class RackShelfChoiceTask(RackTask):
    def setup_demo(self, **kwargs):
        super().setup_demo(**kwargs)
        self.instruction = instruction('plate', 'rack', self.execution_arm)
        self.support_contact_ever = {'rack': False, 'black_shelf': False}
        self.support_stable_counts = {'rack': 0, 'black_shelf': 0}
        self.support_max_stable_counts = {'rack': 0, 'black_shelf': 0}
        self.first_stable_support = None
        self.first_contact_support = None

    def load_actors(self):
        super().load_actors()
        other_xy = self.goal_positions.pop('food_tray')[:2]
        self.scene.remove_actor(self.supports.pop('food_tray').actor)
        data, _, ymin, surface = geometry('shelf')
        category, model, _ = ASSET_IDS['shelf']; root = ASSETS / category
        builder = self.scene.create_actor_builder(); builder.set_physx_body_type('static')
        builder.add_multiple_convex_collisions_from_file(filename=str(root/'collision'/f'base{model}.glb'), scale=data['scale'])
        builder.add_visual_from_file(filename=str(root/'visual'/f'base{model}.glb'), scale=data['scale'])
        entity = builder.build(name='destination_black_shelf')
        self.black_shelf_final_pose = [*other_xy, .740-ymin]
        self.black_shelf_quaternion = t3d.euler.euler2quat(np.pi/2,0,0)
        entity.set_pose(sapien.Pose([*other_xy, -10.], self.black_shelf_quaternion))
        self.supports['black_shelf'] = Actor(entity, deepcopy(data))
        self.goal_positions['black_shelf'] = [*self.black_shelf_final_pose[:2], .740-ymin+surface]
        self.scene_config['safe_half_size'].update(rack=[.21,.14], black_shelf=[.145,.09])
        self.add_prohibit_area(self.supports['black_shelf'], padding=.025)
        # Verify a real gap between the fixture collision bounds.
        shelf_width = float(np.ptp(geometry('shelf')[1][:,0]))
        self.fixture_clearance = abs(self.rack_final_pose[0]-self.black_shelf_final_pose[0])-.21-shelf_width/2
        assert self.fixture_clearance > .025, ('Fixtures overlap', self.fixture_clearance)

    def scene_record(self):
        result = super().scene_record()
        result['support_layout'] = 'side_by_side'
        return result

    def prepare_handoff(self):
        PlateTask.prepare_handoff(self)
        self.tracking = False
        obj = self.objects['plate']; before = obj.get_pose().p.copy()
        self.supports['rack'].actor.set_pose(sapien.Pose(self.rack_final_pose))
        self.supports['black_shelf'].actor.set_pose(sapien.Pose(self.black_shelf_final_pose, self.black_shelf_quaternion))
        for _ in range(125): self.scene.step()
        drift = float(np.linalg.norm(obj.get_pose().p-before))
        assert drift <= .004, ('Fixture placement disturbed held Plate', drift)
        self.max_grasp_drift = max(self.max_grasp_drift, drift)
        self.previous_position = obj.get_pose().p.copy()
        self.inactive_ee_initial = np.asarray(self.get_arm_pose(self.inactive_arm)[:3])
        self.inactive_ee_max_translation = 0.
        self.placement_stable_count = self.stable_count = 0
        self.support_contact_ever = {'rack': False, 'black_shelf': False}
        self.support_stable_counts = {'rack': 0, 'black_shelf': 0}
        self.support_max_stable_counts = {'rack': 0, 'black_shelf': 0}
        self.first_stable_support = self.first_contact_support = None
        self.handoff_scene = self.scene_record()
        verify_scene(self.handoff_scene)
        self.tracking = True
        return deepcopy(self.handoff_scene)

    def record_events(self):
        previous = self.previous_position.copy()
        super().record_events()
        obj = self.objects['plate']; position = obj.get_pose().p
        displacement = float(np.linalg.norm(position-previous))
        touching = set()
        for contact in self.scene.get_contacts():
            names = {body.entity.name for body in contact.bodies}
            for key, actor in self.supports.items():
                if {obj.get_name(), actor.get_name()}.issubset(names): touching.add(key)
        for key in self.supports:
            self.support_contact_ever[key] |= key in touching
            placed = (key in touching and self.active_gripper_open() and displacement < .0002
                      and abs(position[2]-self.goal_positions[key][2]) < .018)
            self.support_stable_counts[key] = self.support_stable_counts[key]+1 if placed else 0
            self.support_max_stable_counts[key] = max(self.support_max_stable_counts[key], self.support_stable_counts[key])
        if self.first_contact_support is None and len(touching) == 1:
            self.first_contact_support = next(iter(touching))
        if self.first_stable_support is None:
            stable = [k for k,v in self.support_stable_counts.items() if v >= self.scene_config['stable_steps']]
            if len(stable) == 1: self.first_stable_support = stable[0]

    def outcome(self):
        result = super().outcome()
        result.update(success_criterion=CRITERION,
            success=bool(result['placement_success'] and self.inactive_ee_max_translation <= .03),
            inactive_tcp_max_displacement_m=.03,
            selection_correct=self.first_stable_support == 'rack',
            first_stable_support=self.first_stable_support, first_contact_support=self.first_contact_support,
            support_contact_ever=deepcopy(self.support_contact_ever),
            support_max_stable_steps=deepcopy(self.support_max_stable_counts),
            support_layout='side_by_side', rack_side=self.execution_arm, fixture_clearance_m=self.fixture_clearance)
        return score_outcome(result, getattr(self, 'rack_shelf_success_criterion', CRITERION))
