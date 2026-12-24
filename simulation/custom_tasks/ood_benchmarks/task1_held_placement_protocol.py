"""Opt-in Task1-Held placement criterion, approved on 2026-11-27.

Install after prepare_handoff, before any policy action. Expert collection and
historical centered_v2 evaluation retain their original criterion. The active
gripper is deliberately absent from all success conditions.
"""
from __future__ import annotations

import math
from types import MethodType


PROTOCOL_ID = "task1_held_place3cm_inactive_tcp5cm_gripper_free_stable125_v1"
SHELF_PROTOCOL_ID = "task1_held_on_shelf_inactive_tcp5cm_gripper_free_stable125_v1"
EXPECTED = {
    "id": PROTOCOL_ID,
    "max_target_center_error_m": 0.03,
    "max_inactive_tcp_displacement_m": 0.05,
    "require_active_gripper_open": False,
    "stable_physics_steps": 125,
    "require_support_contact": True,
    "min_upright_axis_z_exclusive": 0.94,
    "max_target_step_displacement_m_exclusive": 0.0002,
    "max_inactive_object_displacement_m_exclusive": 0.025,
    "require_inactive_gripper_contact": True,
}
SHELF_EXPECTED = {**EXPECTED, "id": SHELF_PROTOCOL_ID}
del SHELF_EXPECTED["max_target_center_error_m"]


def validate_protocol(protocol):
    expected_fields = SHELF_EXPECTED if protocol.get("id") == SHELF_PROTOCOL_ID else EXPECTED
    for key, expected in expected_fields.items():
        if protocol.get(key) != expected:
            raise ValueError(f"{expected_fields['id']}: {key} must be {expected!r}")
    if protocol.get("id") == SHELF_PROTOCOL_ID and "max_target_center_error_m" in protocol:
        raise ValueError("On-shelf protocol must not set a center-distance limit")


def evaluate_placement_metrics(metrics, protocol, previous_stable_steps):
    validate_protocol(protocol)
    placement = {
        "support_contact": bool(metrics["support_contact"]),
        "upright": metrics["upright"] > protocol["min_upright_axis_z_exclusive"],
        "target_still": metrics["target_step_displacement_m"] < protocol["max_target_step_displacement_m_exclusive"],
    }
    if protocol["id"] == PROTOCOL_ID:
        placement["center_within_limit"] = metrics["xy_error_m"] <= protocol["max_target_center_error_m"]
    placement["finite_placement_metrics"] = all(math.isfinite(float(metrics[k])) for k in
        (("xy_error_m", "upright", "target_step_displacement_m") if protocol["id"] == PROTOCOL_ID
         else ("upright", "target_step_displacement_m")))
    stable_steps = previous_stable_steps + 1 if all(placement.values()) else 0
    conditions = dict(placement,
        stable_for_required_steps=stable_steps >= protocol["stable_physics_steps"],
        inactive_tcp_within_limit=metrics["inactive_ee_max_displacement_m"] <= protocol["max_inactive_tcp_displacement_m"],
        inactive_object_within_limit=metrics["inactive_max_displacement_m"] < protocol["max_inactive_object_displacement_m_exclusive"],
        inactive_object_held=metrics["inactive_gripper_contact_points"] > 0,
        finite_inactive_metrics=all(math.isfinite(float(metrics[k])) for k in
            ("inactive_ee_max_displacement_m", "inactive_max_displacement_m", "inactive_gripper_contact_points")))
    result = dict(metrics, success_criterion=protocol["id"],
                active_gripper_open_required=False, stable_steps=stable_steps,
                required_stable_steps=protocol["stable_physics_steps"],
                center_distance_checked=protocol["id"] == PROTOCOL_ID,
                inactive_tcp_tolerance_m=protocol["max_inactive_tcp_displacement_m"],
                success_conditions=conditions, success=all(conditions.values()))
    if protocol["id"] == PROTOCOL_ID:
        result["centering_tolerance_m"] = protocol["max_target_center_error_m"]
    return result


def install_protocol(task, protocol):
    """Replace this evaluation instance only; inherited check_success uses outcome."""
    validate_protocol(protocol)
    if task.handoff is None or not hasattr(task, "central_xy"):
        raise ValueError("Install on a centered Task1-Held instance after physical handoff")
    if task.scene_config["stable_steps"] != protocol["stable_physics_steps"]:
        raise ValueError("Task1-Held must retain 125 consecutive physics steps")
    protocol = dict(protocol)
    task.stable_count = 0
    task.max_inactive_displacement = 0.
    task.max_inactive_ee_displacement = 0.
    task.previous_position = task.objects[task.target].get_pose().p.copy()
    task.placement_protocol_metrics = None

    def record_events(self):
        obj = self.objects[self.target]
        position = obj.get_pose().p
        other = next(k for k in self.pair if k != self.target)
        inactive = math.dist(self.objects[other].get_pose().p, self.handoff["objects"][other]["position"])
        side = "right" if self.execution_arm == "left" else "left"
        inactive_ee = math.dist(self.get_arm_pose(side)[:3], self.handoff[side + "_ee"][:3])
        self.max_inactive_displacement = max(self.max_inactive_displacement, inactive)
        self.max_inactive_ee_displacement = max(self.max_inactive_ee_displacement, inactive_ee)
        self.support_contact = bool(self.check_actors_contact(self.target, "rack"))
        self.xy_error = math.dist(self.base_center(self.target)[:2], self.central_xy)
        self.upright = float(obj.get_pose().to_transformation_matrix()[2, 1])
        metrics = dict(support_contact=self.support_contact, xy_error_m=self.xy_error, upright=self.upright,
            target_step_displacement_m=math.dist(position, self.previous_position),
            inactive_max_displacement_m=self.max_inactive_displacement,
            inactive_ee_max_displacement_m=self.max_inactive_ee_displacement,
            inactive_gripper_contact_points=len(self.get_gripper_actor_contact_position(other)))
        self.placement_protocol_metrics = evaluate_placement_metrics(metrics, protocol, self.stable_count)
        self.stable_count = self.placement_protocol_metrics["stable_steps"]
        self.previous_position = position.copy()

    def outcome(self):
        if self.placement_protocol_metrics is None:
            return dict(success=False, stable_steps=0, required_stable_steps=125,
                        success_criterion=protocol["id"], active_gripper_open_required=False)
        result = dict(self.placement_protocol_metrics)
        result.update(rack_center_xy=self.central_xy.tolist(),
                      object_base_center=self.base_center(self.target).tolist(),
                      placement_reference=("common_rack_center_and_object_base_center" if protocol["id"] == PROTOCOL_ID
                                           else "rack_contact_and_stability; center_distance_diagnostic_only"))
        return result

    task.record_events = MethodType(record_events, task)
    task.outcome = MethodType(outcome, task)
