"""Task2 bottle pick: 5cm lift and a recoverable, simultaneous grasp window.

Opt-in replacement for the historical 9cm protocols. The evaluator must count
physical_success after EVERY physics step and use the YAML's tilt limit in its
outer success check. See docs/guides/task2_success_protocol_lift5cm.md.
"""
from __future__ import annotations

import math


PROTOCOL_ID = "task2_stable_grasp_lift5cm_tcp5cm_tilt15_hold150_v1"


def validate_protocol(protocol):
    expected = {
        "id": PROTOCOL_ID,
        "min_target_lift_m": 0.05,
        "max_inactive_tcp_displacement_m": 0.05,
        "max_bottle_tilt_degrees": 15,
        "stable_hold_physics_steps": 150,
        "inactive_joint_limit_enabled": False,
        "historical_tilt_gate_enabled": False,
    }
    for key, value in expected.items():
        if protocol.get(key) != value:
            raise ValueError(f"Invalid {PROTOCOL_ID} setting: {key} must be {value!r}")


def evaluate_grasp_metrics(metrics, protocol):
    validate_protocol(protocol)
    conditions = {
        "target_lift": metrics["target_lift_m"] >= protocol["min_target_lift_m"],
        "target_contact_distance": metrics["target_grasp_contact_to_tcp_m"] <= 0.085,
        "distractor_still": metrics["distractor_max_displacement_m"] <= 0.015,
        "inactive_tcp_within_limit": metrics["inactive_tcp_displacement_m"] <= 0.05,
        "active_arm_moved": metrics["active_joint_max_deviation_rad"] > 0.1,
        "active_gripper_closed": metrics["gripper_command_normalized"] < 0.8,
        "inactive_gripper_open": metrics["inactive_gripper_command_normalized"] > 0.95,
        "handle_valid": bool(metrics["handle_grasp_valid"]),
        "two_finger_contact": metrics["active_finger_contact_count"] == 2,
        "bottle_tilt_within_limit": metrics["bottle_tilt_degrees"] <= 15,
        "sideways_approach": metrics["gripper_approach_abs_z"] <= 0.35,
        "bottle_body_contact": bool(metrics["bottle_body_contact"]),
    }
    numeric = (
        "target_lift_m", "target_grasp_contact_to_tcp_m", "distractor_max_displacement_m",
        "inactive_tcp_displacement_m", "active_joint_max_deviation_rad",
        "gripper_command_normalized", "inactive_gripper_command_normalized",
        "bottle_tilt_degrees", "gripper_approach_abs_z",
    )
    conditions["finite_metrics"] = all(math.isfinite(float(metrics[k])) for k in numeric)
    return dict(metrics, legacy_physical_success=bool(metrics["physical_success"]),
                success_protocol=protocol["id"], physical_success_conditions=conditions,
                physical_success=all(conditions.values()))


def install_protocol(task, protocol):
    validate_protocol(protocol)
    if task.HOLD_STEPS != protocol["stable_hold_physics_steps"]:
        raise ValueError("Task2 must count 150 consecutive physics steps")
    original = task.grasp_metrics
    task.grasp_metrics = lambda: evaluate_grasp_metrics(original(), protocol)
    bottle_class = next(c for c in type(task).__mro__ if c.__name__ == "pick_cola_or_plate_choice_v1")

    def recoverable_success(self):
        # Preserve parent hold, physical contact, snapshot, visibility and scene
        # validation. Replace only the bottle class's historical tilt veto.
        success = super(bottle_class, self).check_success()
        if self.target_key == "cola_bottle":
            success = bool(success and self.grasp_metrics()["physical_success"])
        return bool(success and all(row["fully_in_frame"] for row in self.head_framing().values()))

    bottle_class.check_success = recoverable_success
