"""Versioned inward-only approach, with a check of the actual TCP path."""
import numpy as np

INWARD_PROTOCOL = 'inward_monotonic_v1'


def inward_outer_x(start_x, grasp_x, legacy_outer_x, arm, minimum_progress):
    sign = 1. if arm == 'left' else -1.
    distance = sign * (grasp_x - start_x)
    if arm not in ('left', 'right') or minimum_progress <= 0 or distance <= 0:
        raise ValueError('The grasp must be inward of the initial TCP')
    old_progress = sign * (legacy_outer_x - start_x)
    minimum = min(minimum_progress, distance / 2.)
    if minimum <= old_progress <= distance:
        return float(legacy_outer_x)
    return float(start_x + sign * np.clip(old_progress, minimum, distance))


def verify_inward_path(x_values, arm, tolerance):
    values = np.asarray(x_values, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError('A finite physical TCP path is required')
    progress = (values-values[0]) * (1. if arm == 'left' else -1.)
    backtrack = float(np.max(np.maximum.accumulate(progress)-progress))
    result = dict(protocol=INWARD_PROTOCOL, samples=len(values),
        initial_tcp_x_m=float(values[0]), final_tcp_x_m=float(values[-1]),
        total_inward_progress_m=float(progress[-1]),
        maximum_outward_from_start_m=float(max(0., -progress.min())),
        maximum_backtrack_m=backtrack, maximum_allowed_backtrack_m=tolerance,
        verified=bool(progress[-1] > 0 and backtrack <= tolerance))
    if not result['verified']:
        raise RuntimeError(f'Actual approach was not basically inward: {result}')
    return result
