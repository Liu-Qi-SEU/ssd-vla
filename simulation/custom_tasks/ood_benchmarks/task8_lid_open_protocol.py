"""Opt-in Comb8 evaluation: a physical opening, regardless of grasp style.

Measure the lid underside relative to the fixed bin, rather than its root
displacement. Dimensions come from task8_open_bin_drawer/assets.py: the exposed
mouth radius is 55mm and the lid underside disk radius is 61.8mm at z=157.5mm.
Opening means a >=30mm gap above the rim or uncovered strip across the mouth.
One real opening is sufficient; reclosure does not erase the event.

This module does not import the simulator or change the expert task class.
"""
from __future__ import annotations

import math
from types import MethodType


PROTOCOL_ID = 'task8_lid_open_gap3cm_event_v1'
LEGACY_PROTOCOL_ID = 'task8_open_bin_drawer_original_stable125_v1'
EXPECTED = dict(
    id=PROTOCOL_ID, minimum_opening_gap_m=.03, lid_seam_height_m=.1575,
    mouth_radius_m=.055, lid_underside_radius_m=.0618,
    success_latched=True, require_gripper_contact=False, require_lid_upright=False,
    require_inactive_arm_still=False, require_drawer_untouched=False,
    required_stable_physics_steps=0,
)


def validate_protocol(protocol):
    if set(protocol) != set(EXPECTED):
        raise ValueError('The versioned Comb8 opening protocol has unexpected fields')
    for key, value in EXPECTED.items():
        if protocol[key] != value:
            raise ValueError(f'{PROTOCOL_ID}: {key} must be {value!r}')


def _pose(matrix):
    if len(matrix) != 4 or any(len(row) != 4 for row in matrix):
        raise ValueError('Expected a finite 4x4 rigid pose')
    a = [[float(v) for v in row] for row in matrix]
    if not all(math.isfinite(v) for row in a for v in row):
        raise ValueError('Nonfinite object pose cannot establish opening')
    if any(abs(a[3][j] - (1 if j == 3 else 0)) > 1e-5 for j in range(4)):
        raise ValueError('Invalid homogeneous pose')
    for i in range(3):
        for j in range(3):
            if abs(sum(a[k][i] * a[k][j] for k in range(3)) - (i == j)) > 1e-4:
                raise ValueError('Invalid rotation in object pose')
    det = (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
           - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
           + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))
    if abs(det - 1) > 1e-4:
        raise ValueError('Pose must have a proper rotation')
    return a


def opening_geometry(world_from_body, world_from_lid, protocol=EXPECTED):
    """Exact highest point of the circular underside; conservative side gap.

Side gap is the uncovered width along the center offset, conservatively using
the full lid disk radius even when tilted. Both distances are in the bin frame,
so moving the whole assembly cannot count as opening.
"""
    validate_protocol(protocol)
    body, lid = _pose(world_from_body), _pose(world_from_lid)
    rotation = [[sum(body[k][i] * lid[k][j] for k in range(3))
                 for j in range(3)] for i in range(3)]
    translation = [sum(body[k][i] * (lid[k][3] - body[k][3]) for k in range(3))
                   for i in range(3)]
    seam = protocol['lid_seam_height_m']
    center = [translation[i] + rotation[i][2] * seam for i in range(3)]
    radius = protocol['lid_underside_radius_m']
    vertical_gap = max(0., center[2] + radius * math.hypot(rotation[2][0], rotation[2][1]) - seam)
    offset = math.hypot(center[0], center[1])
    side_gap = max(0., offset + protocol['mouth_radius_m'] - radius)
    gap = max(vertical_gap, side_gap)
    return dict(lid_underside_center_in_bin_m=center,
                rim_gap_m=vertical_gap, uncovered_mouth_width_m=side_gap,
                lid_center_horizontal_offset_m=offset, opening_gap_m=gap,
                minimum_opening_gap_m=protocol['minimum_opening_gap_m'],
                opened_now=bool(gap >= protocol['minimum_opening_gap_m'] - 1e-9))


class OpeningTracker:
    def __init__(self, protocol=EXPECTED):
        validate_protocol(protocol)
        self.protocol = dict(protocol)
        self.ever_opened = False
        self.physics_steps = 0
        self.first_open_physics_step = None
        self.max_rim_gap_m = 0.
        self.max_uncovered_mouth_width_m = 0.
        self.metrics = None

    def observe(self, body, lid, *, initial=False):
        metrics = opening_geometry(body, lid, self.protocol)
        if initial and metrics['opened_now']:
            raise ValueError('Evaluation must start with a closed lid')
        if not initial:
            self.physics_steps += 1
        if metrics['opened_now'] and not self.ever_opened:
            self.first_open_physics_step = self.physics_steps
        self.ever_opened |= metrics['opened_now']
        self.max_rim_gap_m = max(self.max_rim_gap_m, metrics['rim_gap_m'])
        self.max_uncovered_mouth_width_m = max(self.max_uncovered_mouth_width_m,
                                               metrics['uncovered_mouth_width_m'])
        self.metrics = dict(metrics, success=self.ever_opened, ever_opened=self.ever_opened,
                            first_open_physics_step=self.first_open_physics_step,
                            observed_physics_steps=self.physics_steps,
                            max_rim_gap_m=self.max_rim_gap_m,
                            max_uncovered_mouth_width_m=self.max_uncovered_mouth_width_m)
        return dict(self.metrics)


def install_protocol(task, protocol=EXPECTED):
    """Install on one initialized bin evaluation instance before policy actions."""
    validate_protocol(protocol)
    if task.spec['target'] != 'bin' or not task.tracking:
        raise ValueError('Install on a bin target after begin_policy, before policy actions')
    if hasattr(task, 'lid_open_tracker'):
        raise ValueError('Opening protocol is already installed')
    if abs(task.asset['lid_cut_height_m'] - protocol['lid_seam_height_m']) > 1e-8:
        raise ValueError('Lid geometry differs from the versioned B02 protocol')
    tracker = OpeningTracker(protocol)
    tracker.observe(task.bin_body.get_pose().to_transformation_matrix(),
                    task.lid.get_pose().to_transformation_matrix(), initial=True)
    legacy_events, legacy_outcome = task.record_events, task.outcome
    task.lid_open_tracker = tracker

    def record_events(self):
        # Keep old contacts and arm motion as diagnostics, without success gates.
        legacy_events()
        tracker.observe(self.bin_body.get_pose().to_transformation_matrix(),
                        self.lid.get_pose().to_transformation_matrix())

    def outcome(self):
        result = dict(legacy_outcome())
        result['legacy_stable_grasp_success'] = result['success']
        result.update(success=tracker.ever_opened, success_criterion=PROTOCOL_ID,
                      lid_opening=dict(tracker.metrics))
        return result

    task.record_events = MethodType(record_events, task)
    task.outcome = MethodType(outcome, task)
