"""Passive left/right placement-choice observer for the fixed 5 cm protocol."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

CRITERION = 'task5_held_alignment5cm_choice_v1'


class PlacementChoice:
    """Latch the first released placement, without requiring stack alignment."""

    def __init__(self, anchors, expected, radius=.12, dwell_steps=25):
        self.anchors = {side: np.asarray(p, dtype=float).copy() for side, p in anchors.items()}
        assert set(self.anchors) == {'left', 'right'} and expected in self.anchors
        assert np.linalg.norm(self.anchors['left'][:2] - self.anchors['right'][:2]) > 2 * radius
        self.expected, self.radius, self.dwell_steps = expected, radius, dwell_steps
        self.side, self.candidate, self.count, self.physics_steps = None, None, 0, 0
        self.chosen_at = None

    def update(self, position, released, lifted):
        self.physics_steps += 1
        if self.side is not None:
            return
        p = np.asarray(position)
        candidates = [side for side, anchor in self.anchors.items()
                      if released and lifted and np.linalg.norm(p[:2] - anchor[:2]) <= self.radius
                      and 0 <= p[2] - anchor[2] <= .20]
        candidate = candidates[0] if len(candidates) == 1 else None
        self.count = self.count + 1 if candidate is not None and candidate == self.candidate else (1 if candidate else 0)
        self.candidate = candidate
        if self.count >= self.dwell_steps:
            self.side, self.chosen_at = candidate, self.physics_steps

    def result(self):
        return dict(expected_side=self.expected, selected_side=self.side,
                    status=('unselected' if self.side is None else 'correct' if self.side == self.expected else 'wrong'),
                    correct=self.side == self.expected, chosen_at_physics_step=self.chosen_at,
                    radius_m=self.radius, dwell_physics_steps=self.dwell_steps,
                    height_interval_m=[0, .20], anchors={k: p.tolist() for k, p in self.anchors.items()})


def install(task, trace_path):
    assert task.scene_config['success_xy_tolerance'] == .05
    assert task.scene_config['stable_steps'] == 125
    anchors = {side: task.initial_poses[side + '_target'][:3, 3].copy() for side in ('left', 'right')}
    choice = PlacementChoice(anchors, task.destination)
    native_events, native_outcome = task.record_events, task.outcome
    trace = Path(trace_path)
    trace.parent.mkdir(parents=True, exist_ok=True)

    def events():
        native_events()
        released = task.is_left_gripper_open() if task.execution_arm == 'left' else task.is_right_gripper_open()
        old_side = choice.side
        choice.update(task.objects['source'].get_pose().p, released, task.grasp_lift_success)
        if choice.physics_steps % 25 == 0 or old_side != choice.side:
            row = dict(physics_step=choice.physics_steps, control_steps=task.take_action_cnt,
                       choice=choice.result(), stack=native_outcome())
            with trace.open('a') as stream:
                stream.write(json.dumps(row) + '\n')

    def outcome():
        result = native_outcome()
        result.update(success_criterion=CRITERION, alignment_tolerance_m=.05, selection=choice.result())
        return result

    task.record_events, task.outcome = events, outcome
    return choice
