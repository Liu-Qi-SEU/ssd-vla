"""Normalized follower command and joint feedback units."""

import numpy as np


RAW_LOW = np.array([-150000, 0, -170000, -100000, -65000, -120000], dtype=np.float64)
RAW_HIGH = np.array([150000, 180000, 0, 100000, 65000, 120000], dtype=np.float64)
PIPER_LOW = np.tile(np.array([-100] * 6 + [0], dtype=np.float64), 2)
PIPER_HIGH = np.full(14, 100.0)


def _check(value, trailing, name):
    array = np.asarray(value, dtype=np.float64)
    if array.ndim < 1 or array.shape[-1] != trailing or not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite with last dimension {trailing}")
    return array


def piper_to_model(value, *, allow_outside_joints=False):
    """Follower1/right first normalized positions -> left-first radians/opening."""
    source = _check(value, 14, "Piper state")
    # Only the six joint measurements may be extrapolated. Grippers retain
    # their normal units and bounds even when an encoder crosses an endpoint.
    checked = slice(6, None, 7) if allow_outside_joints else slice(None)
    values = source[..., checked]
    low, high = PIPER_LOW[checked], PIPER_HIGH[checked]
    if np.any(values < low - 1e-3) or np.any(values > high + 1e-3):
        raise ValueError("Piper state outside driver range")
    source = source.copy()
    source[..., checked] = np.clip(values, low, high)
    result = np.empty_like(source)
    for src, dst in ((7, 0), (0, 7)):
        raw = (source[..., src : src + 6] + 100) / 200 * (RAW_HIGH - RAW_LOW) + RAW_LOW
        result[..., dst : dst + 6] = np.deg2rad(raw / 1000)
        result[..., dst + 6] = source[..., src + 6] / 100
    return result.astype(np.float32)


def model_to_piper(value):
    """Left-first absolute radians/opening -> follower1/right first positions."""
    source = _check(value, 14, "Model action")
    result = np.empty_like(source)
    for src, dst in ((7, 0), (0, 7)):
        raw = np.rad2deg(source[..., src : src + 6]) * 1000
        result[..., dst : dst + 6] = (raw - RAW_LOW) / (RAW_HIGH - RAW_LOW) * 200 - 100
        result[..., dst + 6] = source[..., src + 6] * 100
    return result.astype(np.float32)
