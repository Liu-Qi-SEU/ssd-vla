"""Bimanual EEF actions: adjacent translation/rotation and absolute grippers.

The RLDS source remains the recorded absolute EEF state and next-frame target
used by the source demonstrations. Rotation actions are local-frame rotation vectors, avoiding Euler
coordinate jumps while retaining the model's 14D ALOHA action shape.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from dream_robotwin.data.pose import (
    ACTION_DIM,
    ACTION_HORIZON,
    quat_to_rpy_wxyz,
)

ACTION_CONTRACT_ID = "robotwin_aloha_recorded_eef_adjacent_xyz_rotvec_absolute_gripper"
ACTION_SPACE = "eef_adjacent_xyz_rotvec_absolute_gripper_14d"
ACTION_CONTRACT_METADATA = {
    "id": ACTION_CONTRACT_ID,
    "horizon": ACTION_HORIZON,
    "dimension": ACTION_DIM,
    "representation": "bimanual end-effector local rotation vector and world translation delta",
    "layout": [
        "left_dx",
        "left_dy",
        "left_dz",
        "left_local_rx",
        "left_local_ry",
        "left_local_rz",
        "left_gripper_absolute",
        "right_dx",
        "right_dy",
        "right_dz",
        "right_local_rx",
        "right_local_ry",
        "right_local_rz",
        "right_gripper_absolute",
    ],
    "delta_reference": "previous absolute EEF target; first action references observation.proprio",
    "rotation": "shortest local-frame rotation vector, q_target = q_previous * exp(rotvec)",
    "gripper": "absolute next-target gripper state in [0,1], not normalized",
    "normalization": "symmetric BOUNDS for 12 signed motion dimensions; absolute grippers not normalized",
    "rlds_source_action": "absolute next-frame recorded RoboTwin endpose xyz+rpy+gripper, final frame repeated",
    "rlds_source_state": "current-frame recorded RoboTwin endpose xyz+rpy+gripper",
    "robotwin_target": "absolute EEF xyz+quaternion+gripper target, passed to take_action(action_type='ee')",
}


def _quat_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = np.moveaxis(left, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(right, -1, 0)
    return np.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        axis=-1,
    )


def _quat_from_rpy(rpy: np.ndarray) -> np.ndarray:
    half = np.asarray(rpy, dtype=np.float64) / 2.0
    cr, cp, cy = np.moveaxis(np.cos(half), -1, 0)
    sr, sp, sy = np.moveaxis(np.sin(half), -1, 0)
    return np.stack(
        (
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ),
        axis=-1,
    )


def encode_relative_eef_action_chunks(targets: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Encode absolute targets [N,H,14] using observed start states [N,14]."""
    values = np.asarray(targets, dtype=np.float64)
    initial = np.asarray(starts, dtype=np.float64)
    if values.ndim != 3 or values.shape[-1] != ACTION_DIM or initial.shape != (len(values), ACTION_DIM):
        raise ValueError(f"expected targets [N,H,{ACTION_DIM}] and starts [N,{ACTION_DIM}]")
    previous = np.concatenate((initial[:, None], values[:, :-1]), axis=1)
    output = np.empty_like(values)
    for offset in (0, 7):
        output[..., offset : offset + 3] = values[..., offset : offset + 3] - previous[..., offset : offset + 3]
        before = _quat_from_rpy(previous[..., offset + 3 : offset + 6])
        after = _quat_from_rpy(values[..., offset + 3 : offset + 6])
        before[..., 1:] *= -1
        relative = _quat_multiply(before, after)
        relative *= np.where(relative[..., :1] < 0, -1.0, 1.0)
        vector = relative[..., 1:]
        magnitude = np.linalg.norm(vector, axis=-1, keepdims=True)
        angle = 2.0 * np.arctan2(magnitude, relative[..., :1])
        scale = np.divide(angle, magnitude, out=np.full_like(angle, 2.0), where=magnitude > 1e-8)
        rotation = vector * scale
        # Identical recorded orientations have exactly zero physical rotation.
        # q^-1*q can retain roundoff (~1e-17 rad); normalizing that residue
        # into a Motion basis would create an arbitrary non-still label.
        # Compare the source coordinates, preserving genuine small rotations.
        unchanged = np.all(values[..., offset + 3 : offset + 6]
                           == previous[..., offset + 3 : offset + 6], axis=-1)
        output[..., offset + 3 : offset + 6] = np.where(unchanged[..., None], 0.0, rotation)
        output[..., offset + 6] = values[..., offset + 6]
    return output.astype(np.float32)


def center_motion_bounds_on_zero(action_statistics: dict) -> dict:
    """Make zero motion map to normalized zero under Dream's BOUNDS scheme."""
    result = dict(action_statistics)
    low = np.asarray(result["min"], dtype=np.float64).copy()
    high = np.asarray(result["max"], dtype=np.float64).copy()
    if low.shape != (ACTION_DIM,) or high.shape != (ACTION_DIM,):
        raise ValueError("expected 14D action bounds")
    for offset in (0, 7):
        width = np.maximum(np.maximum(np.abs(low[offset : offset + 6]), np.abs(high[offset : offset + 6])), 1e-6)
        low[offset : offset + 6], high[offset : offset + 6] = -width, width
    result["min"] = low.tolist()
    result["max"] = high.tolist()
    return result


def decode_relative_eef_actions(actions: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Return absolute [H,14] EEF targets from the observed chunk start."""
    values = np.asarray(actions, dtype=np.float64)
    initial = np.asarray(start, dtype=np.float64).reshape(-1)
    if values.ndim != 2 or values.shape[-1] != ACTION_DIM or initial.shape != (ACTION_DIM,):
        raise ValueError(f"expected actions [H,{ACTION_DIM}] and start [{ACTION_DIM}]")
    result = np.empty_like(values)
    positions = [initial[:3].copy(), initial[7:10].copy()]
    rotations = [_quat_from_rpy(initial[3:6]), _quat_from_rpy(initial[10:13])]
    for step, action in enumerate(values):
        for side, offset in enumerate((0, 7)):
            positions[side] += action[offset : offset + 3]
            vector = action[offset + 3 : offset + 6]
            angle = np.linalg.norm(vector)
            if angle < 1e-8:
                delta = np.array([1.0, *(vector / 2.0)], dtype=np.float64)
            else:
                delta = np.array([np.cos(angle / 2.0), *(vector * (np.sin(angle / 2.0) / angle))])
            rotations[side] = _quat_multiply(rotations[side], delta)
            rotations[side] /= np.linalg.norm(rotations[side])
            result[step, offset : offset + 3] = positions[side]
            result[step, offset + 3 : offset + 6] = quat_to_rpy_wxyz(rotations[side])
            result[step, offset + 6] = action[offset + 6]
    return result.astype(np.float32)


def _tf_quat_from_rpy(rpy: Any) -> Any:
    import tensorflow as tf

    cr, cp, cy = tf.unstack(tf.cos(rpy / 2.0), axis=-1)
    sr, sp, sy = tf.unstack(tf.sin(rpy / 2.0), axis=-1)
    return tf.stack(
        (
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ),
        axis=-1,
    )


def _tf_quat_multiply(left: Any, right: Any) -> Any:
    import tensorflow as tf

    w1, x1, y1, z1 = tf.unstack(left, axis=-1)
    w2, x2, y2, z2 = tf.unstack(right, axis=-1)
    return tf.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        axis=-1,
    )


def robotwin_aloha_eef_relative_action_transform(traj: dict[str, Any]) -> dict[str, Any]:
    """Dream chunk transform: adjacent EEF motion with absolute gripper targets."""
    import tensorflow as tf

    targets = tf.cast(traj["action"], tf.float32)
    starts = tf.cast(traj["observation"]["proprio"][:, -1, :], tf.float32)
    previous = tf.concat((starts[:, None, :], targets[:, :-1, :]), axis=1)
    parts = []
    for offset in (0, 7):
        translation = targets[..., offset : offset + 3] - previous[..., offset : offset + 3]
        before = _tf_quat_from_rpy(previous[..., offset + 3 : offset + 6])
        after = _tf_quat_from_rpy(targets[..., offset + 3 : offset + 6])
        relative = _tf_quat_multiply(tf.concat((before[..., :1], -before[..., 1:]), axis=-1), after)
        relative = relative * tf.where(relative[..., :1] < 0.0, -1.0, 1.0)
        vector = relative[..., 1:]
        magnitude = tf.norm(vector, axis=-1, keepdims=True)
        angle = 2.0 * tf.atan2(magnitude, relative[..., :1])
        scale = tf.where(magnitude > 1e-8, angle / tf.maximum(magnitude, 1e-8), 2.0)
        unchanged = tf.reduce_all(tf.equal(targets[..., offset + 3 : offset + 6],
                                          previous[..., offset + 3 : offset + 6]), axis=-1, keepdims=True)
        rotation = tf.where(unchanged, tf.zeros_like(vector), vector * scale)
        parts.extend((translation, rotation, targets[..., offset + 6 : offset + 7]))
    traj["action"] = tf.concat(parts, axis=-1)
    return traj
