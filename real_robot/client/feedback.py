"""Shared follower health, feedback and command shaping."""

import os
from pathlib import Path
import time
import numpy as np
from common import NAMES
from hardware_health import motor_drive_faults

LOW = np.array([-100] * 6 + [0] + [-100] * 6 + [0], dtype=float)

JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper"]


def position_bounds(dim, state=None, joint_soft_limit=None):
    low = LOW[:dim].copy()
    high = np.full(dim, 100.0, dtype=float)
    if state is not None:
        state = np.asarray(state, dtype=float)
        if (
            state.shape != (dim,)
            or not np.isfinite(state).all()
            or np.any(state < low)
            or np.any(state > high)
        ):
            raise ValueError("Invalid normalized feedback for position bounds")
    if joint_soft_limit is not None:
        if not np.isfinite(joint_soft_limit) or not 0 < joint_soft_limit <= 100:
            raise ValueError("Invalid joint soft limit")
        for k in range(dim):
            if k % 7 == 6:
                continue
            low[k] = min(-joint_soft_limit, state[k]) if state is not None else -joint_soft_limit
            high[k] = max(joint_soft_limit, state[k]) if state is not None else joint_soft_limit
    return low, high


class SmoothTarget:
    """Continuous command shaping; gripper obstruction is not joint tracking error."""

    def __init__(
        self, initial, speed=5.0, gripper_speed=10.0, accel=20.0, gripper_accel=40.0, joint_soft_limit=None
    ):
        self.last = np.asarray(initial, float).copy()
        self.filtered = self.last.copy()
        self.velocity = np.zeros_like(self.last)
        self.rates = np.tile([speed] * 6 + [gripper_speed], 2)[: len(self.last)]
        self.accel = np.tile([accel] * 6 + [gripper_accel], 2)[: len(self.last)]
        if self.last.shape not in ((7,), (14,)) or not np.isfinite(self.last).all():
            raise ValueError("Invalid initial command")
        if (
            not np.isfinite(self.rates).all()
            or not np.isfinite(self.accel).all()
            or np.any(self.rates <= 0)
            or np.any(self.accel <= 0)
        ):
            raise ValueError("Invalid speed/acceleration limits")
        self.grippers = np.arange(6, len(self.last), 7)
        self.relative = np.full(len(self.last), 1.5)
        self.relative[self.grippers] = 5.0
        self.anchor = self.last.copy()
        self.stall_time = np.zeros(len(self.last))
        self.stall_direction = np.zeros(len(self.last))
        self.gripper_status = ["tracking"] * len(self.grippers)
        self.contact_command = {}
        self.contact_position = {}
        self.contact_pending = {}
        self.contact_releasing = set()
        self.contact_evidence = np.zeros(len(self.last))
        self.contact_loss = np.zeros(len(self.last))
        self.brake_axes = []
        self.brake_events = 0
        self.joint_soft_limit = joint_soft_limit

    def pause(self):
        self.velocity.fill(0)
        self.filtered = self.last.copy()

    def tracking_velocity(self, raw, filtered, dt):
        return (filtered - self.last) / 0.20

    def braking_target(self, desired, hard_low, hard_high):
        return desired

    def bounded_velocity(self, requested, lower, upper):
        return np.clip(np.clip(requested, -self.rates, self.rates), lower, upper)

    def control_bounds(self, raw, state):
        if np.any(raw < LOW[: len(raw)]) or np.any(raw > 100):
            raise RuntimeError("Unvalidated target outside position limits")
        if np.any(state < LOW[: len(state)]) or np.any(state > 100):
            raise RuntimeError("Feedback outside normalized position limits")
        return position_bounds(len(raw), state, self.joint_soft_limit)

    def step(self, raw, state, dt, gripper_feedback=None):
        raw = np.asarray(raw, float).copy()
        state = np.asarray(state, float)
        if (
            raw.shape != self.last.shape
            or state.shape != self.last.shape
            or not np.isfinite([*raw, *state, dt]).all()
            or not 0 < dt <= 0.2
        ):
            raise RuntimeError("Invalid smooth control sample or deadline gap")
        position_low_bound, position_high_bound = self.control_bounds(raw, state)
        raw = np.clip(raw, position_low_bound, position_high_bound)
        self.filtered = np.clip(self.filtered, position_low_bound, position_high_bound)
        holding = []
        release_bridge = []
        for j, k in enumerate(self.grippers):
            fb = gripper_feedback[j] if gripper_feedback is not None and j < len(gripper_feedback) else None
            effort = fb.get("effort_raw") if isinstance(fb, dict) else None
            healthy = isinstance(fb, dict) and fb.get("enabled") is True and fb.get("faults") == []
            fresh = (
                healthy
                and isinstance(fb.get("timestamp"), (int, float))
                and 0 <= time.time() - fb["timestamp"] <= 0.3
            )
            loaded = (
                fresh and isinstance(effort, (int, float)) and np.isfinite(effort) and abs(effort) >= 500
            )
            # Effort supports contact, but does not prove the intended object was grasped.
            if k in self.contact_command:
                if raw[k] > state[k] + 2.0:
                    if not fresh:
                        raise RuntimeError(f"{NAMES[k]} invalid contact feedback during release")
                    if abs(self.last[k] - state[k]) > 6.0:
                        raise RuntimeError(f"{NAMES[k]} contact release deviation; stopped")
                    release_bridge.append(k)
                    self.contact_releasing.add(k)
                    self.contact_pending.pop(k, None)
                    del self.contact_command[k]
                    del self.contact_position[k]
                    self.stall_time[k] = 0.0
                    self.contact_evidence[k] = 0.0
                    self.contact_loss[k] = 0.0
                    self.anchor[k] = state[k]
                    self.stall_direction[k] = 0.0
                else:
                    if not fresh:
                        raise RuntimeError(
                            f"{NAMES[k]} contact feedback stale, disabled or faulted; stopped"
                        )
                    self.contact_loss[k] = 0.0 if loaded else self.contact_loss[k] + dt
                    if (
                        self.contact_loss[k] >= 0.5
                        or abs(state[k] - self.contact_position[k]) > 2.0
                        or abs(self.last[k] - state[k]) > 6.0
                    ):
                        raise RuntimeError(
                            f"{NAMES[k]} contact lost or gripper moved during hold; stopped without tightening"
                        )
                    raw[k] = self.contact_command[k]
                    holding.append(k)
                    if k in self.contact_pending:
                        pending = self.contact_pending[k]
                        pending["elapsed"] += dt
                        if abs(state[k] - pending["anchor"]) > 0.6:
                            pending["anchor"] = float(state[k])
                            pending["stable"] = 0.0
                        else:
                            pending["stable"] += dt
                        pending["loaded"] = pending["loaded"] + dt if loaded else 0.0
                        if pending["stable"] >= 0.5 and pending["loaded"] >= 0.3:
                            del self.contact_pending[k]
                        elif pending["elapsed"] >= 1.0:
                            raise RuntimeError(f"{NAMES[k]} contact confirmation timed out; stopped")
                    self.gripper_status[j] = (
                        "contact_confirm" if k in self.contact_pending else "contact_hold"
                    )
                    continue
            gap = self.last[k] - state[k]
            if k in self.contact_releasing:
                if fresh and -6.0 <= gap < -5.0 and raw[k] > state[k] + 2.0:
                    release_bridge.append(k)
                else:
                    self.contact_releasing.discard(k)
            if loaded and -6.0 <= gap <= -4.5 and raw[k] < state[k] - 2.0 and 2.0 < state[k] < 98.0:
                self.contact_command[k] = float(self.last[k])
                self.contact_position[k] = float(state[k])
                self.contact_pending[k] = {
                    "elapsed": 0.0,
                    "stable": 0.0,
                    "loaded": 0.0,
                    "anchor": float(state[k]),
                }
                self.contact_loss[k] = 0.0
                raw[k] = self.last[k]
                holding.append(k)
                self.gripper_status[j] = "contact_confirm"
                continue
            direction = float(np.sign(gap)) if abs(gap) > 2.0 and (raw[k] - state[k]) * gap > 0 else 0.0
            progress = (state[k] - self.anchor[k]) * direction >= 0.3
            if direction == 0 or direction != self.stall_direction[k] or progress:
                self.anchor[k] = state[k]
                self.stall_time[k] = 0.0
                self.contact_evidence[k] = 0.0
            else:
                self.stall_time[k] += dt
                self.contact_evidence[k] = (
                    self.contact_evidence[k] + dt if direction < 0 and loaded else 0.0
                )
            self.stall_direction[k] = direction
            if (
                direction < 0
                and self.stall_time[k] >= 0.5
                and self.contact_evidence[k] >= 0.3
                and 2.0 < state[k] < 98.0
            ):
                # Retain the last sent setpoint; never deepen closure or increase force.
                self.contact_command[k] = float(self.last[k])
                self.contact_position[k] = float(state[k])
                self.contact_loss[k] = 0.0
                raw[k] = self.last[k]
                holding.append(k)
                self.gripper_status[j] = "contact_hold"
                continue
            label = "opening" if direction > 0 else "closing"
            if direction and self.stall_time[k] >= 2.0:
                raise RuntimeError(
                    f"{NAMES[k]} {label} stalled for 2s: "
                    f"feedback={state[k]:.3f}, command={self.last[k]:.3f}; "
                    "contact evidence insufficient; stopped without force increase"
                )
            delta = raw[k] - state[k]
            self.gripper_status[j] = (
                "opening" if delta > 2.0 else ("closing" if delta < -2.0 else "tracking")
            )
        if self.contact_pending:
            # Hold the last sent posture during bounded contact confirmation.
            raw = self.last.copy()
            self.filtered = self.last.copy()
            self.velocity.fill(0.0)
        for k in holding:
            self.filtered[k] = self.last[k]
            self.velocity[k] = 0.0
        filtered = self.filtered + (1 - np.exp(-dt / 0.15)) * (raw - self.filtered)
        desired = self.tracking_velocity(raw, filtered, dt)
        # Feedback can lead the last command while an out-of-soft-limit start moves
        # inward. Keep the existing setpoint feasible during bounded deceleration.
        command_low_bound = np.minimum(position_low_bound, self.last)
        command_high_bound = np.maximum(position_high_bound, self.last)
        position_low = np.maximum(command_low_bound, state - self.relative)
        position_high = np.minimum(command_high_bound, state + self.relative)
        # Only retained contact setpoints and an opening release may use this
        # bounded corridor. No deeper closing command is allowed through it.
        for k in holding + release_bridge:
            position_low[k] = min(position_low[k], self.last[k])
            position_high[k] = max(position_high[k], self.last[k])
        up_distance = np.maximum(0.0, position_high - self.last)
        down_distance = np.maximum(0.0, self.last - position_low)

        def braking_speed(distance):
            return (
                2
                * self.accel
                * distance
                / (np.sqrt((self.accel * dt) ** 2 + 2 * self.accel * distance) + self.accel * dt)
            )

        hard_low = np.maximum.reduce(
            [-self.rates, (position_low - self.last) / dt, -braking_speed(down_distance)]
        )
        hard_high = np.minimum.reduce(
            [self.rates, (position_high - self.last) / dt, braking_speed(up_distance)]
        )
        lower = np.maximum(hard_low, self.velocity - self.accel * dt)
        upper = np.minimum(hard_high, self.velocity + self.accel * dt)
        conflict = lower > upper
        velocity = self.bounded_velocity(self.braking_target(desired, hard_low, hard_high), lower, upper)
        self.brake_axes = []
        for k in np.flatnonzero(conflict):
            candidate = np.clip(self.velocity[k], hard_low[k], hard_high[k])
            # Safety braking may exceed nominal deceleration, never speed up or reverse.
            if (
                hard_low[k] > hard_high[k]
                or abs(candidate) > abs(self.velocity[k]) + 1e-9
                or candidate * self.velocity[k] < -1e-9
            ):
                raise RuntimeError(
                    f"Unsafe following deviation: axis={NAMES[k]}, feedback={state[k]:.4f}, last_command={self.last[k]:.4f}; stopped"
                )
            velocity[k] = candidate
            self.brake_axes.append(int(k))
        if self.brake_axes:
            self.brake_events += 1
        command = self.last + velocity * dt
        self.filtered = filtered
        self.velocity = velocity
        self.last = command.copy()
        return command


def feedback(
    arms, require_enabled=False, arm2_reference=None, *, expected_move=1, extrapolate_joint_feedback=False
):
    values = []
    for arm in arms:
        for get in (arm.bus.piper.GetArmJointMsgs, arm.bus.piper.GetArmGripperMsgs):
            age = time.time() - get().time_stamp
            if not 0 <= age <= 0.3:
                raise RuntimeError(f"{arm.id}: stale feedback {age:.3f}s")
        gm = arm.bus.piper.GetArmGripperMsgs()
        gs = getattr(gm, "gripper_state", None)
        status = getattr(gs, "foc_status", None)
        flags = (
            "voltage_too_low",
            "motor_overheating",
            "driver_overcurrent",
            "driver_overheating",
            "sensor_status",
            "driver_error_status",
        )
        faults = [name for name in flags if status is not None and getattr(status, name, False)]
        status_code = getattr(gs, "status_code", None)
        arm._deploy_gripper = {
            "effort_raw": getattr(gs, "grippers_effort", None),
            "faults": faults,
            "enabled": getattr(status, "driver_enable_status", None),
            "status_code": status_code,
            "timestamp": gm.time_stamp,
        }
        if require_enabled:
            if status is None:
                raise RuntimeError(f"{arm.id}: gripper status unavailable; stopped")
            if faults:
                raise RuntimeError(f"{arm.id}: gripper faulted: {faults}; stopped")
            if not status.driver_enable_status:
                code = f"0x{status_code:02X}" if isinstance(status_code, int) else "unavailable"
                raise RuntimeError(f"{arm.id}: gripper disabled (status_code={code}); stopped")
            motor_faults = motor_drive_faults(arm.bus.piper)
            if motor_faults:
                raise RuntimeError(f"{arm.id}: motor driver fault: {motor_faults}; stopped")
        enabled = arm.bus.piper.GetArmEnableStatus() if require_enabled else [True] * 6
        if require_enabled and (len(enabled) != 6 or not all(enabled)):
            raise RuntimeError(f"{arm.id}: motors are not all enabled; no automatic enabling")
        if require_enabled:
            mode_msg = arm.bus.piper.GetArmStatus()
            age = time.time() - mode_msg.time_stamp
            if not 0 <= age <= 0.3:
                raise RuntimeError(f"{arm.id}: stale arm status {age:.3f}s; stopped")
            mode = mode_msg.arm_status
            if (
                expected_move not in (0, 1)
                or int(mode.ctrl_mode) != 1
                or int(mode.mode_feed) != expected_move
                or int(mode.teach_status) not in (0, 2)
                or int(mode.arm_status) != 0
                or int(mode.err_code) != 0
            ):
                raise RuntimeError(
                    f"{arm.id}: unsafe control mode: ctrl_mode={mode.ctrl_mode}, "
                    f"move_mode={mode.mode_feed}, teach_status={mode.teach_status}, "
                    f"arm_status={mode.arm_status}, err_code={mode.err_code}; stopped"
                )
        if extrapolate_joint_feedback:
            # T3 needs the encoder measurement beyond its normalized action
            # range to compute the actual starting end-effector pose.
            obs = arm.bus.get_action(extrapolate_joints=True)
            values.extend(obs[n] for n in JOINTS)
        else:
            obs = arm.get_observation()
            values.extend(obs[n + ".pos"] for n in JOINTS)
    if arm2_reference is not None:
        if len(arms) != 1:
            raise RuntimeError("Arm1-only mode must connect exactly one arm")
        values.extend(arm2_reference)
    values = np.asarray(values, float)
    if values.shape not in ((7,), (14,)) or not np.isfinite(values).all():
        raise RuntimeError("Invalid state")
    return values


def check_other_controllers():
    blocked = {
        "collect.py",
        "onsite.py",
        "refinement_deploy.py",
        "record_rgbd.py",
        "shadow.py",
        "integration_control.py",
        "deploy.py",
        "clipped_task4_deploy.py",
        "clipped_first_step.py",
        "stepwise_deploy.py",
        "return_to_task4_start.py",
        "piper-dual-teleoperate",
        "piper-dual-ui",
        "ui.py",
        "teleop_ui.py",
        "arm_setup_ui.py",
    }
    for proc in Path("/proc").glob("[0-9]*"):
        if proc.name == str(os.getpid()):
            continue
        try:
            args = (proc / "cmdline").read_bytes().split(b"\0")
            if any(Path(arg.decode(errors="replace")).name in blocked for arg in args if arg):
                raise RuntimeError(f"Another capture/control program is running: PID {proc.name}")
        except (PermissionError, FileNotFoundError, ProcessLookupError):
            continue


GRIP_FAULTS = (
    "voltage_too_low",
    "motor_overheating",
    "driver_overcurrent",
    "driver_overheating",
    "sensor_status",
    "driver_error_status",
)


def read_status(arm):
    message = arm.GetArmStatus()
    gripper_message = arm.GetArmGripperMsgs()
    for name, sample in (("arm", message), ("gripper", gripper_message)):
        age = time.time() - sample.time_stamp
        if not 0 <= age <= 0.3:
            raise RuntimeError(f"{name} feedback stale: {age:.3f}s")
    status = message.arm_status
    gripper = gripper_message.gripper_state
    enabled = arm.GetArmEnableStatus()
    grip_enabled = bool(gripper.foc_status.driver_enable_status)
    faults = motor_drive_faults(arm)
    faults.extend("gripper." + key for key in GRIP_FAULTS if getattr(gripper.foc_status, key))
    if not -1000 <= int(gripper.grippers_angle) <= 100000:
        faults.append("gripper.angle_invalid")
    return status, enabled, grip_enabled, faults
