"""Observe Task2 selection without changing dynamics or task-success checks."""
from __future__ import annotations

import gzip
import hashlib
import json
import math
from pathlib import Path

PROTOCOL_ID = "task2_requested_gripper_target_contact_v1"


def validate_protocol(protocol):
    expected = dict(id=PROTOCOL_ID, contact_impulse_min=1e-8,
                    max_inactive_tcp_displacement_m=.05,
                    max_distractor_displacement_m=.015,
                    min_inactive_gripper_open=.95,
                    min_active_joint_motion_rad=.1,
                    first_contact_policy="simultaneous_objects_are_ambiguous",
                    primary_choice_policy="any_target_finger_contact_with_simultaneous_constraints",
                    inactive_tcp_scope="current_displacement_at_contact_matching_original_success")
    for key, value in expected.items():
        if protocol.get(key) != value:
            raise ValueError(f"Invalid choice protocol: {key} must be {value!r}")


class ContactChoiceTracker:
    """Pure bookkeeping; contacts are sets of object names for each gripper."""

    def __init__(self, protocol, required_arm, target="cola_bottle", distractor="plate"):
        validate_protocol(protocol)
        if required_arm not in ("left", "right"):
            raise ValueError(required_arm)
        self.protocol, self.required_arm = protocol, required_arm
        self.inactive_arm = "right" if required_arm == "left" else "left"
        self.target, self.distractor = target, distractor
        self.first_contact = None
        self.first_valid_contact = None
        self.first_target_contact_step = self.first_valid_target_contact_step = None
        self.target_contact_steps = self.valid_target_contact_steps = 0
        self.max_inactive_tcp_m = self.max_distractor_m = 0.
        self.choice_correct = False

    def observe(self, step, contacts, metrics, scene_valid=True):
        active = set(contacts.get(self.required_arm, ()))
        inactive = set(contacts.get(self.inactive_arm, ()))
        numeric = ("inactive_tcp_displacement_m", "distractor_max_displacement_m",
                   "inactive_gripper_command_normalized", "active_joint_max_deviation_rad")
        finite = all(math.isfinite(float(metrics[k])) for k in numeric)
        if finite:
            self.max_inactive_tcp_m = max(self.max_inactive_tcp_m, float(metrics[numeric[0]]))
            self.max_distractor_m = max(self.max_distractor_m, float(metrics[numeric[1]]))
        conditions = dict(
            finite_metrics=finite,
            inactive_tcp_within_limit=metrics[numeric[0]] <= self.protocol["max_inactive_tcp_displacement_m"],
            distractor_still=metrics[numeric[1]] <= self.protocol["max_distractor_displacement_m"],
            inactive_gripper_open=metrics[numeric[2]] > self.protocol["min_inactive_gripper_open"],
            active_arm_moved=metrics[numeric[3]] > self.protocol["min_active_joint_motion_rad"],
            inactive_gripper_not_touching_objects=not inactive,
            scene_valid=bool(scene_valid),
        )
        relevant = active & {self.target, self.distractor}
        label = ("ambiguous" if len(relevant) > 1 else
                 "target" if self.target in relevant else
                 "distractor" if self.distractor in relevant else None)
        event = dict(physics_step=int(step), object=label, conditions=dict(conditions))
        if label and self.first_contact is None:
            self.first_contact = event
        valid = all(conditions.values())
        if label and valid and self.first_valid_contact is None:
            self.first_valid_contact = event
        if self.target in active:
            self.target_contact_steps += 1
            if self.first_target_contact_step is None:
                self.first_target_contact_step = int(step)
            if valid:
                self.valid_target_contact_steps += 1
                self.choice_correct = True
                if self.first_valid_target_contact_step is None:
                    self.first_valid_target_contact_step = int(step)
        return conditions

    def summary(self):
        first = self.first_contact["object"] if self.first_contact else "none"
        first_valid = self.first_valid_contact["object"] if self.first_valid_contact else "none"
        return dict(protocol=PROTOCOL_ID, required_arm=self.required_arm, target=self.target,
                    choice_correct=self.choice_correct,
                    target_ever_touched=self.target_contact_steps > 0,
                    first_contact=self.first_contact, first_contact_label=first,
                    first_valid_contact=self.first_valid_contact,
                    first_valid_contact_label=first_valid,
                    first_choice_correct=first_valid == "target",
                    first_target_contact_step=self.first_target_contact_step,
                    first_valid_target_contact_step=self.first_valid_target_contact_step,
                    target_contact_physics_steps=self.target_contact_steps,
                    valid_target_contact_physics_steps=self.valid_target_contact_steps,
                    entire_episode_max_inactive_tcp_m=self.max_inactive_tcp_m,
                    entire_episode_max_distractor_m=self.max_distractor_m)


class Task2ContactObserver:
    """Read real SAPIEN impulses after each physics step and persist a timeline."""

    def __init__(self, task, protocol, trace_path):
        self.task = task
        self.tracker = ContactChoiceTracker(protocol, task.required_arm, task.target_key,
                                            next(k for k in task.objects if k != task.target_key))
        self.fingers = {side: {joint.child_link.get_name()
                              for joint, _, _ in getattr(task.robot, side + "_gripper")}
                        for side in ("left", "right")}
        if self.fingers["left"] & self.fingers["right"]:
            raise ValueError("Gripper link names must distinguish the two arms")
        self.trace_path = Path(trace_path)
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = gzip.open(self.trace_path, "wt", encoding="utf-8", compresslevel=1)
        self.closed = False
        self.steps = 0

    def observe(self, metrics, step):
        task = self.task
        contacts = {side: set() for side in self.fingers}
        for contact in task.scene.get_contacts():
            names = {body.entity.name for body in contact.bodies}
            objects = names & set(task.objects)
            if not objects or not any(
                    math.sqrt(sum(float(x) ** 2 for x in p.impulse)) > self.tracker.protocol["contact_impulse_min"]
                    for p in contact.points):
                continue
            for side, fingers in self.fingers.items():
                if names & fingers:
                    contacts[side].update(objects)
        # Read existing frame bookkeeping; do not render extra images or step physics.
        trajectory_visible = all(
            all(row["head_visible_pixels"][i] >= max(80, .2 * task.initial_visibility["visible_pixels"][key])
                for i, key in enumerate(task.objects))
            for row in task.frame_states if "head_visible_pixels" in row)
        side_ok = (task.target.get_pose().p[0] < 0) == (task.required_arm == "left")
        conditions = self.tracker.observe(step, contacts, metrics,
                                          bool(task.plan_success and trajectory_visible and side_ok))
        row = dict(physics_step=int(step), contacts={k: sorted(v) for k, v in contacts.items()},
                   conditions=conditions, inactive_tcp_m=metrics["inactive_tcp_displacement_m"],
                   distractor_m=metrics["distractor_max_displacement_m"],
                   inactive_gripper=metrics["inactive_gripper_command_normalized"],
                   active_joint_motion_rad=metrics["active_joint_max_deviation_rad"],
                   target_lift_m=metrics["target_lift_m"], bottle_tilt_degrees=metrics["bottle_tilt_degrees"],
                   original_physical_success=bool(metrics["physical_success"]))
        self.stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        self.steps += 1

    def summary(self):
        return dict(self.tracker.summary(), timeline=str(self.trace_path), observed_physics_steps=self.steps)

    def finish(self):
        if not self.closed:
            self.stream.close()
            self.closed = True
        result = self.summary()
        h = hashlib.sha256()
        with self.trace_path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
        return dict(result, timeline_sha256=h.hexdigest())
