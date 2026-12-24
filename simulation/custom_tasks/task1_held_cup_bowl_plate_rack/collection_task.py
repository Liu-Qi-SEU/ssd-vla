"""Small physical changes to the approved two-object held state."""
from copy import deepcopy
import numpy as np
import transforms3d as t3d
from envs.utils import ArmTag
from custom_tasks.task1_held_cup_bowl_plate_rack.task import Task1Held


class CollectionTask(Task1Held):
    def setup_demo(self, **kwargs):
        self.jitter = kwargs.pop('held_jitter')
        self.replay_held_jitter = kwargs.pop('replay_held_jitter', False)
        super().setup_demo(**kwargs)

    def prepare_handoff(self):
        super().prepare_handoff()
        self.tracking = False
        self.baseline_handoff = deepcopy(self.handoff)
        self.handoff = None
        # Replay the approved grasp/lift first, then physically move both held
        # objects. Nothing from this initialization is saved as policy data.
        if not self.replay_held_jitter:
            for side, count in self.prefix_path_counts.items():
                setattr(self, side+'_joint_path', getattr(self, side+'_joint_path')[:count])
            self.need_plan = True
        for side in ('left', 'right'):
            kind = self.assignment[side]
            pivot = np.array(self.baseline_handoff['objects'][kind]['position'])
            ee = np.asarray(self.get_arm_pose(side))
            delta = self.jitter[side]
            rotation = t3d.euler.euler2mat(0, 0, np.deg2rad(delta['yaw_degrees']))
            position = pivot + delta['translation_m'] + rotation @ (ee[:3]-pivot)
            quaternion = t3d.quaternions.mat2quat(rotation @ t3d.quaternions.quat2mat(ee[3:]))
            self.move(self.move_to_pose(ArmTag(side), position.tolist()+quaternion.tolist()))
            assert self.plan_success, f'Held perturbation planning failed: {side}'
        before = {kind: obj.get_pose().p.copy() for kind, obj in self.objects.items()}
        for _ in range(150):
            self.scene.step()
        self.handoff = self.scene_record()
        self.perturbation_checks = {}
        for side, kind in self.assignment.items():
            obj = self.objects[kind]
            baseline = self.baseline_handoff['objects'][kind]
            translation = obj.get_pose().p-np.array(baseline['position'])
            requested = np.array(self.jitter[side]['translation_m'])
            drift = float(np.linalg.norm(obj.get_pose().p-before[kind]))
            relative = t3d.quaternions.quat2mat(obj.get_pose().q) @ t3d.quaternions.quat2mat(baseline['quaternion']).T
            roll, pitch, yaw = np.rad2deg(t3d.euler.mat2euler(relative))
            contacts = len(self.get_gripper_actor_contact_position(kind))
            check = dict(translation_m=translation.tolist(), tracking_error_m=(translation-requested).tolist(),
                         rotation_degrees=[roll, pitch, yaw], settled_drift_m=drift, contact_points=contacts)
            self.perturbation_checks[side] = check
            assert contacts and drift < .004, f'Perturbation lost stable contact: {side} {check}'
            assert np.max(np.abs(translation-requested)) < .003, f'Perturbation position mismatch: {check}'
            assert np.all(np.abs(translation) < [.013, .013, .008]), f'Excessive position change: {check}'
            yaw_limit = self.scene_config['held_yaw_limits_by_type'][kind]
            assert abs(roll) < 2 and abs(pitch) < 2 and abs(yaw) < yaw_limit+1.5, f'Excessive rotation: {check}'
            assert abs(yaw-self.jitter[side]['yaw_degrees']) < 1.5, f'Yaw tracking mismatch: {check}'
        self.prefix_path_counts = {side: (len(getattr(self, side+'_joint_path')) if self.need_plan else getattr(self, side+'_cnt'))
                                   for side in ('left', 'right')}
        # Counts include exactly one additional physical held motion per arm.
        assert set(self.prefix_path_counts.values()) == {4}, self.prefix_path_counts
        self.stable_count = 0
        self.max_inactive_displacement = 0.
        self.max_inactive_ee_displacement = 0.
        self.previous_position = self.objects[self.target].get_pose().p.copy()
        self.tracking = True
        self.debug('perturbed_held_start')
