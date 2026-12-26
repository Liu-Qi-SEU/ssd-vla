"""Piper X MOVE_J tracking limits, gripper tracking and flange checks."""

import time
import numpy as np
import flange_limits
import piper_x as px
from ik import chain


class JointTarget(px.CoordinatedTarget):
    """Piper X joint preview and control share the actual encoder starting pose."""

    # Use the existing deployment command envelope. Historical reports retain
    # their original acceleration and grip profile for reproducible replay.
    legacy = False

    def __init__(self, q, *, limits=None):
        params = flange_limits.checked({} if limits is None else limits)
        super().__init__(
            q,
            gripper_speed=3 if self.legacy else params["gripper_speed"],
            accel=10 if self.legacy else params["joint_accel"],
            gripper_accel=40,
        )
        # For joints, derive the coordination scale from stopping distance
        # v²/(2a) within the existing feedback window. SmoothTarget further
        # reduces it each tick for actual lag, joint boundaries and discrete dt.
        joints = np.arange(len(self.last)) % 7 != 6
        self.rates[joints] = np.minimum(
            params["joint_speed"], np.sqrt(2 * self.accel[joints] * self.relative[joints])
        )
        self.low, self.high = np.tile(Flange.target_bounds_normalized, (1, 2))

    def tracking_velocity(self, raw, filtered, dt):
        # Track the current model frame without cascading two lag filters.
        # Aim to stop at the target within the acceleration budget, keeping
        # all six joints on the same line. Retain the contact-aware grippers.
        velocity = super().tracking_velocity(raw, filtered, dt)
        for offset in (0, 7):
            axes = slice(offset, offset + 6)
            gap = raw[axes] - self.last[axes]
            travel = np.max(np.abs(gap) / self.accel[axes])
            velocity[axes] = gap * (2 / (np.sqrt(dt * dt + 2 * travel) + dt))
        return velocity

    def start_velocity(self, velocity, lower, upper):
        # Apply mandatory braking first, then coordinate any remaining
        # acceleration. The caller rejects an empty feasible interval.
        return np.clip(velocity, lower, upper)

    def braking_target(self, desired, hard_low, hard_high):
        # Scale towards the feasible braking velocity before coordinating
        # acceleration. A small dt change can lower the bound below last speed.
        target = desired.copy()
        for offset in (0, 7):
            axes = slice(offset, offset + 6)
            v = target[axes]
            limit = np.where(v > 0, hard_high[axes], -hard_low[axes])
            ratio = np.divide(limit, abs(v), out=np.ones_like(v), where=v != 0)
            v *= np.clip(ratio.min(), 0.0, 1.0)
        return target

    def control_bounds(self, raw, state):
        # An uncommanded side is represented by a fixed feedback placeholder.
        # Its original coordinates must survive subsequent small sensor drift.
        if np.any((state[6::7] < 0) | (state[6::7] > 100)):
            raise ValueError("夹爪反馈越界")
        outside = (raw < self.low) | (raw > self.high)
        if outside[6::7].any() or np.any(outside & (raw != self.last)):
            raise ValueError("MOVE_J 目标超出 Piper X 范围")
        return np.minimum(self.low, self.last), np.maximum(self.high, self.last)


def check_targets(cmd, controlled):
    """Validate the actual moving sides before any driver can silently clip."""
    angles = px.joint_raw(cmd)
    for i in controlled:
        if not 0 <= cmd[7 * i + 6] <= 100:
            raise ValueError(f"follower{i + 1} 夹爪目标越界")
        gap = np.minimum(angles[i] - px.X_LOW, px.X_HIGH - angles[i])
        if np.any(gap < -1e-6):
            j = int(gap.argmin())
            raise ValueError(
                f"follower{i + 1} J{j + 1} MOVE_J 目标 {angles[i, j] / 1000:+.4f}° "
                f"超出 Piper X 目标范围 [{px.X_LOW[j] / 1000:g}, {px.X_HIGH[j] / 1000:g}]°"
            )
    return angles


class LoadedTarget(JointTarget):
    """Preserve existing contact on controlled grippers. Empty starts are valid."""

    def __init__(self, q, grips, *, controlled=(0, 1), limits=None):
        super().__init__(q, limits=limits)
        self.preloaded = set()
        for i, k in enumerate((6, 13)):
            fb = grips[i]
            if not isinstance(fb, dict) or fb.get("enabled") is not True or fb.get("faults") != []:
                raise ValueError(f"follower{i + 1} 夹爪未使能或故障反馈异常")
            stamp = fb.get("timestamp")
            if not isinstance(stamp, (int, float)) or not 0 <= time.time() - stamp <= 0.3:
                raise ValueError(f"follower{i + 1} 夹爪反馈时间无效或过期")
            if i not in controlled:
                continue
            effort = fb.get("effort_raw")
            if not isinstance(effort, (int, float)) or not np.isfinite(effort):
                raise ValueError(f"follower{i + 1} 夹爪力度反馈无效")
            # An empty gripper must track the model without arming contact loss.
            if abs(effort) < 500 or not 2 < q[k] < 98:
                continue
            # Keep a virtual anchor for tracking. Never send the measured width
            # as a new setpoint while loaded, which would relax the grasp.
            self.contact_position[k] = self.contact_command[k] = float(q[k])
            self.preloaded.add(k)

    def step(self, raw, state, dt, gripper_feedback=None):
        cmd = super().step(raw, state, dt, gripper_feedback)
        self.preloaded.intersection_update(self.contact_command)
        return cmd

    def send(self, arm, i, cmd, errors, guard):
        if arm.id != f"follower{i + 1}" or i not in (0, 1):
            raise RuntimeError("从臂顺序错误")
        # Legacy bus._unnormalize clips J5/J6 at the capture endpoints.
        # Reuse the exact feedback scale, then truncate to SDK millidegrees.
        targets = check_targets(cmd, (i,))
        angles = [int(v) for v in targets[i]]
        sdk = arm.bus.piper
        guard()
        sdk.ModeCtrl(1, px.MOVE_J, px.SPEED_PERCENT, 0)
        errors.check()
        guard()
        sdk.JointCtrl(*angles)
        errors.check()
        k = 7 * i + 6
        if k not in self.preloaded:
            guard()
            opening = arm.bus._unnormalize({"gripper": float(cmd[k])})["gripper"]
            sdk.GripperCtrl(opening, 500, 1, 0)
            errors.check()


class Flange(px.PiperX):
    extrapolate_joint_feedback = True
    target_bounds_rad = np.deg2rad(np.stack([px.X_LOW, px.X_HIGH]) / 1000)
    # The affine capture scale remains the unit for rates and tracking gaps.
    # J5 and J6 can have legal targets beyond +/-100 on this scale.
    target_bounds_normalized = np.column_stack(
        [
            (np.stack([px.X_LOW, px.X_HIGH]) - px.RAW_LOW) * 200 / (px.RAW_HIGH - px.RAW_LOW) - 100,
            [0.0, 100.0],
        ]
    )

    @classmethod
    def CalFK(cls, q):
        p, _, r = chain(cls, np.asarray(q, float))
        h = np.hypot(r[0, 0], r[1, 0])
        rpy = np.arctan2([r[2, 1], -r[2, 0], r[1, 0]], [r[2, 2], h, r[0, 0]])
        return [np.r_[p[-1] * 1000, np.rad2deg(rpy)]]


class FlangeWorkspace:
    """Check feedback and bounded commands, including mixed poses during sequential sends."""

    def _check_state(self, q):
        q = np.asarray(q, float)
        if q.shape != (14,) or not np.isfinite(q).all() or np.any(q[6::7] < 0) or np.any(q[6::7] > 100):
            raise ValueError("双臂状态或夹爪反馈无效")

    def check(self, q):
        self._check_state(q)

    def segment(self, start, end):
        self._check_state(start)
        self._check_state(end)

    def check_command(self, previous, measured, command):
        """Check one MOVE_J tick after joint_motion_feedback checked measured."""
        check_targets(command, px.controlled_indices(getattr(self, "side", "both")))
        self.segment(previous, command)
        if not np.array_equal(previous, measured):
            self.segment(measured, command)
        # If either side is identical (including its gripper), the two mixed
        # poses are exactly the measured pose and the full command. Never use
        # an epsilon or the requested side: the parked arm can actually drift.
        if np.array_equal(measured[:7], command[:7]) or np.array_equal(measured[7:], command[7:]):
            self.check(command)
        else:
            self.check(np.r_[command[:7], measured[7:]])
            self.check(np.r_[measured[:7], command[7:]])
