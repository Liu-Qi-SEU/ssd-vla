"""Comb9 pickup with a fixed inactive arm and continuous 1cm TCP limit."""
from dataclasses import dataclass, field

import numpy as np

PROTOCOL = 'comb9_center_bottle_side_mug_handle_prompt_tcp1cm_eval25_v2'
CRITERION = 'comb9_mug_same_side_grasp_lift4cm_inactive_tcp1cm_history_v1'
TCP_LIMIT_M = .01


@dataclass
class InactiveTCPMonitor:
    initial_xyz: np.ndarray
    max_displacement_m: float = 0.
    first_violation_physics_step: int | None = None
    trace: list = field(default_factory=list)

    def __post_init__(self):
        self.initial_xyz = np.asarray(self.initial_xyz, dtype=np.float64).copy()
        assert self.initial_xyz.shape == (3,) and np.isfinite(self.initial_xyz).all()
        self.trace.append([0., *self.initial_xyz.tolist()])

    def observe(self, xyz, physics_step):
        position = np.asarray(xyz, dtype=np.float64)
        assert position.shape == (3,) and np.isfinite(position).all()
        distance = float(np.linalg.norm(position - self.initial_xyz))
        self.max_displacement_m = max(self.max_displacement_m, distance)
        if distance > TCP_LIMIT_M and self.first_violation_physics_step is None:
            self.first_violation_physics_step = int(physics_step)
        self.trace.append([float(physics_step), *position.tolist()])

    @property
    def passed(self):
        return self.max_displacement_m <= TCP_LIMIT_M


def success(pickup_event, monitor):
    return pickup_event is not None and monitor.passed
