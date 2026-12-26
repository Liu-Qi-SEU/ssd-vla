"""Continuous leader mapping initialized once per capture session; output remains absolute follower commands."""

import numpy as np
from tools.start_pose import vector, LOW, NAMES, PreparationNotReady
from tools.start_pose import JOINTS, GRIPPERS, saved_command

HANDOFF_TOLERANCE = np.full(14, 10.0)


class EpisodeHandoff:
    def __init__(self, leader_anchor, reference):
        self.anchor = vector(leader_anchor).copy()
        self.target = saved_command(reference)
        self.state = vector(reference["state"]).copy()
        if np.any(np.abs(self.anchor - self.target) > HANDOFF_TOLERANCE):
            raise PreparationNotReady("主臂仍离起点太远，请先大致回位")
        self.offset = self.target - self.anchor
        self.gripper_modes = {}
        for k in GRIPPERS:
            a, t = self.anchor[k], self.target[k]
            if self.state[k] <= 3:
                mode = "closed_endpoint"
                gain = (100 - t) / (100 - a) if a < 100 else float("inf")
            elif self.state[k] >= 97:
                mode = "open_endpoint"
                gain = t / a if a > 0 else float("inf")
            else:
                mode = "interior"
                gain = max(
                    t / a if a > 0 else float("inf"), (100 - t) / (100 - a) if a < 100 else float("inf")
                )
            if not np.isfinite(gain) or gain > 2:
                raise PreparationNotReady(f"{NAMES[k]} 接管比例过大，请将主臂夹爪再靠近起点开度{t:.2f}")
            self.gripper_modes[int(k)] = mode
        self.first = True

    def __call__(self, leader):
        leader = vector(leader)
        if self.first:
            if np.max(np.abs(leader - self.anchor)) > 0.5:
                raise PreparationNotReady("按Enter后主臂立即移动，请先保持静止，尚未发送接管目标")
            self.first = False
            return self.target.copy()
        command = np.clip(leader + self.offset, LOW, 100.0)
        for k, mode in self.gripper_modes.items():
            a, t, m = self.anchor[k], self.target[k], leader[k]
            if mode == "closed_endpoint":
                command[k] = t + (100 - t) * np.clip((m - a) / (100 - a), 0, 1)
            elif mode == "open_endpoint":
                command[k] = t * np.clip(m / a, 0, 1)
            else:
                command[k] = np.interp(m, [0, a, 100], [0, t, 100])
        return vector(command).copy()

    def metadata(self):
        return {
            "type": "bounded_episode_handoff_v1",
            "leader_anchor": self.anchor.tolist(),
            "follower_command_anchor": self.target.tolist(),
            "joint_offset": self.offset[JOINTS].tolist(),
            "gripper_modes": {NAMES[k]: v for k, v in self.gripper_modes.items()},
            "coarse_tolerance": HANDOFF_TOLERANCE.tolist(),
            "action_semantics": "actual sent absolute follower positions; not raw master positions",
        }
