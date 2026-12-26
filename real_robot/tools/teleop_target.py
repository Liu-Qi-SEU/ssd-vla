"""Capture target shaping in normalized position units; no hardware imports."""

import numpy as np
from tools.start_pose import vector, LOW, JOINTS


DEFAULTS = {
    "enabled": True,
    "sdk_speed_percent": 30,
    "follow_mode": "position_velocity",
    "joint_speed": 20.0,
    "joint_accel": 80.0,
    "gripper_speed": 40.0,
    "gripper_accel": 160.0,
    "target_time_constant_s": 0.08,
    "tracking_time_constant_s": 0.12,
    "joint_following_window": 4.0,
}


def settings(config):
    unknown = set(config) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown teleop settings: {sorted(unknown)}")
    cfg = {**DEFAULTS, **config}
    if not isinstance(cfg["enabled"], bool):
        raise ValueError("teleop.enabled must be a boolean")
    if cfg["follow_mode"] not in ("position_velocity", "high_follow"):
        raise ValueError("teleop.follow_mode must be position_velocity or high_follow")
    ratio = cfg["sdk_speed_percent"]
    if isinstance(ratio, bool) or not isinstance(ratio, int) or not 1 <= ratio <= 100:
        raise ValueError("sdk_speed_percent must be an integer in [1, 100]")
    for name in set(DEFAULTS) - {"enabled", "sdk_speed_percent", "follow_mode"}:
        if isinstance(cfg[name], bool) or not np.isfinite(cfg[name]) or cfg[name] <= 0:
            raise ValueError(f"teleop.{name} must be finite and positive")
    return cfg


class TeleopTarget:
    """Bound velocity/acceleration and brake before the joint feedback corridor.

    Initialize from the last transmitted alignment target, never measured state.
    A tighter safety corridor can override deceleration only to slow an axis;
    an infeasible corridor stops sending instead of making a position jump.
    Grippers have command shaping but no feedback corridor (object contact).
    """

    def __init__(self, initial, config):
        self.cfg = settings(config)
        self.last = vector(initial).copy()
        self.filtered = self.last.copy()
        self.velocity = np.zeros(14)
        c = self.cfg
        self.rates = np.tile([c["joint_speed"]] * 6 + [c["gripper_speed"]], 2)
        self.accel = np.tile([c["joint_accel"]] * 6 + [c["gripper_accel"]], 2)

    def step(self, target, state, dt):
        target, state = vector(target), vector(state)
        if not np.isfinite(dt) or not 0 < dt <= 0.2:
            raise RuntimeError("Invalid teleop control interval; stopped sending")
        if not self.cfg["enabled"]:
            self.last = target.copy()
            return target.copy()
        filtered = self.filtered + (-np.expm1(-dt / self.cfg["target_time_constant_s"])) * (
            target - self.filtered
        )
        desired = np.clip(
            (filtered - self.last) / self.cfg["tracking_time_constant_s"], -self.rates, self.rates
        )
        lo = LOW.copy()
        hi = np.full(14, 100.0)
        window = self.cfg["joint_following_window"]
        lo[JOINTS] = np.maximum(lo[JOINTS], state[JOINTS] - window)
        hi[JOINTS] = np.minimum(hi[JOINTS], state[JOINTS] + window)
        # Stop after a large unexpected feedback displacement. Do not clamp a
        # previously sent command back to feedback and create a new jump.
        if np.any(self.last < lo - 1e-6) or np.any(self.last > hi + 1e-6):
            raise RuntimeError("Teleop joint feedback left command corridor; stopped sending")

        def braking_speed(distance):
            distance = np.maximum(0.0, distance)
            return (
                2
                * self.accel
                * distance
                / (np.sqrt((self.accel * dt) ** 2 + 2 * self.accel * distance) + self.accel * dt)
            )

        hard_lo = np.maximum.reduce([-self.rates, (lo - self.last) / dt, -braking_speed(self.last - lo)])
        hard_hi = np.minimum.reduce([self.rates, (hi - self.last) / dt, braking_speed(hi - self.last)])
        lower = np.maximum(hard_lo, self.velocity - self.accel * dt)
        upper = np.minimum(hard_hi, self.velocity + self.accel * dt)
        velocity = np.clip(desired, lower, upper)
        for k in np.flatnonzero(lower > upper):
            candidate = np.clip(self.velocity[k], hard_lo[k], hard_hi[k])
            if (
                hard_lo[k] > hard_hi[k]
                or abs(candidate) > abs(self.velocity[k]) + 1e-9
                or candidate * self.velocity[k] < -1e-9
            ):
                raise RuntimeError("Teleop cannot brake within feedback corridor; stopped sending")
            velocity[k] = candidate
        self.filtered = filtered
        self.velocity = velocity
        self.last = self.last + velocity * dt
        return vector(self.last).copy()
