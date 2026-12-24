from __future__ import annotations

import math


def validate_protocol(protocol):
    if protocol["id"] != "task2_inactive_tcp_5cm_v2":
        raise ValueError("Unknown Task2 success protocol")
    if protocol["inactive_joint_limit_enabled"] is not False:
        raise ValueError("Task2 v2 records inactive joint movement without gating on it")
    if protocol["max_inactive_tcp_displacement_m"] != 0.05:
        raise ValueError("Task2 v2 requires a fixed 0.05m inactive TCP limit")


def evaluate_grasp_metrics(metrics, protocol):
    validate_protocol(protocol)
    conditions = {
        "target_lift": metrics["target_lift_m"] >= 0.09,
        "target_contact_distance": metrics["target_grasp_contact_to_tcp_m"] <= 0.085,
        "distractor_still": metrics["distractor_max_displacement_m"] <= 0.015,
        "inactive_tcp_within_limit": metrics["inactive_tcp_displacement_m"] <= protocol["max_inactive_tcp_displacement_m"],
        "active_arm_moved": metrics["active_joint_max_deviation_rad"] > 0.1,
        "active_gripper_closed": metrics["gripper_command_normalized"] < 0.8,
        "inactive_gripper_open": metrics["inactive_gripper_command_normalized"] > 0.95,
        "handle_valid": bool(metrics["handle_grasp_valid"]),
        "two_finger_contact": metrics["active_finger_contact_count"] == 2,
    }
    numeric_fields = (
        "target_lift_m", "target_grasp_contact_to_tcp_m", "distractor_max_displacement_m",
        "inactive_tcp_displacement_m", "active_joint_max_deviation_rad",
        "gripper_command_normalized", "inactive_gripper_command_normalized",
    )
    conditions["finite_metrics"] = all(math.isfinite(float(metrics[field])) for field in numeric_fields)
    return dict(metrics, legacy_physical_success=bool(metrics["physical_success"]),
                success_protocol=protocol["id"], physical_success_conditions=conditions,
                physical_success=all(conditions.values()))


def install_protocol(task, protocol):
    validate_protocol(protocol)
    original = task.grasp_metrics
    task.grasp_metrics = lambda: evaluate_grasp_metrics(original(), protocol)
