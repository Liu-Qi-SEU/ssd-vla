"""Warn about recorded actions outside the deployment soft position range."""

import numpy as np

from tools.start_pose import JOINTS, LOW, NAMES


JOINT_MARGIN = 5.0  # Match training/deploy.py's joint soft margin.
SOFT_LOW = LOW.copy()
SOFT_HIGH = np.full(14, 100.0)
SOFT_LOW[JOINTS] += JOINT_MARGIN
SOFT_HIGH[JOINTS] -= JOINT_MARGIN


class EpisodeSoftLimitWarning:
    """Arm each axis after its first safe state; warn on later action excursions."""

    def __init__(self):
        self.armed_frame = None
        self.armed_frames = {}
        self.violating_frames = 0
        self.axes = {}
        self._side = np.zeros(14, dtype=np.int8)

    def observe(self, state, action, frame):
        state = np.asarray(state, dtype=float)
        action = np.asarray(action, dtype=float)
        if (
            state.shape != (14,)
            or action.shape != (14,)
            or not np.isfinite(state).all()
            or not np.isfinite(action).all()
        ):
            raise ValueError("Recorded state and action must each contain 14 finite normalized positions")
        safe_state = (state >= SOFT_LOW) & (state <= SOFT_HIGH)
        for index in np.flatnonzero(safe_state):
            self.armed_frames.setdefault(NAMES[index], frame)
        if self.armed_frame is None and len(self.armed_frames) == len(NAMES):
            self.armed_frame = frame
        active = np.array([name in self.armed_frames for name in NAMES])
        outside = active & ((action < SOFT_LOW) | (action > SOFT_HIGH))
        side = np.where(outside, np.where(action < SOFT_LOW, -1, 1), 0)
        if outside.any():
            self.violating_frames += 1
        crossings = []
        for index in np.flatnonzero(outside):
            name = NAMES[index]
            excess = float(max(SOFT_LOW[index] - action[index], action[index] - SOFT_HIGH[index]))
            if name not in self.axes:
                self.axes[name] = {"first_frame": frame, "frames": 0, "crossings": 0, "max_excess": 0.0}
            if side[index] != self._side[index]:
                self.axes[name]["crossings"] += 1
                crossings.append(
                    (name, float(action[index]), float(SOFT_LOW[index]), float(SOFT_HIGH[index]))
                )
            self.axes[name]["frames"] += 1
            self.axes[name]["max_excess"] = max(self.axes[name]["max_excess"], excess)
        self._side = side
        return crossings

    def report(self):
        return {
            "joint_soft_range": [float(SOFT_LOW[0]), float(SOFT_HIGH[0])],
            "gripper_soft_range": [float(SOFT_LOW[6]), float(SOFT_HIGH[6])],
            "armed_frame": self.armed_frame,
            "armed_frames": self.armed_frames,
            "unarmed_axes": [name for name in NAMES if name not in self.armed_frames],
            "violating_frames": self.violating_frames,
            "axes": self.axes,
        }
