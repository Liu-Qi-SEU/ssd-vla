"""Recorded absolute EEF state and official XPolicyLab pose adapters."""

from __future__ import annotations

from typing import Any

import numpy as np

ACTION_DIM = 14
ACTION_HORIZON = 25
SOURCE_SCHEMA_ID = "robotwin_recorded_absolute_eef_xyz_rpy_gripper"


def _quat_matrix(quat_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(quat_wxyz, dtype=np.float64)
    norm = np.sqrt(w * w + x * x + y * y + z * z)
    if norm == 0:
        return np.eye(3)
    w, x, y, z = np.asarray([w, x, y, z]) / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _matrix_rpy(matrix: np.ndarray) -> np.ndarray:
    """Inverse of ``_rpy_matrix`` with the conventional [-pi, pi) wrapping."""
    r = np.asarray(matrix, dtype=np.float64)
    pitch = np.arcsin(np.clip(-r[2, 0], -1.0, 1.0))
    if abs(np.cos(pitch)) > 1e-8:
        roll = np.arctan2(r[2, 1], r[2, 2])
        yaw = np.arctan2(r[1, 0], r[0, 0])
    else:
        roll = 0.0
        yaw = np.arctan2(-r[0, 1], r[1, 1])
    return _wrap_angle(np.asarray([roll, pitch, yaw], dtype=np.float64))


def _wrap_angle(value: np.ndarray) -> np.ndarray:
    return (np.asarray(value) + np.pi) % (2.0 * np.pi) - np.pi


def rpy_to_quat_wxyz(rpy: np.ndarray) -> np.ndarray:
    """Convert RPY (Rz(yaw) @ Ry(pitch) @ Rx(roll)) to a wxyz quaternion."""
    roll, pitch, yaw = np.asarray(rpy, dtype=np.float64)
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return np.asarray(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float32,
    )


def robotwin_aloha_eef_standardize(traj: dict[str, Any]) -> dict[str, Any]:
    """Expose recorded EEF state/action directly to Dream's RLDS loader."""
    import tensorflow as tf

    traj["observation"]["state"] = tf.ensure_shape(
        tf.cast(traj["observation"]["state"], tf.float32), [None, ACTION_DIM]
    )
    traj["action"] = tf.ensure_shape(tf.cast(traj["action"], tf.float32), [None, ACTION_DIM])
    return traj


def eef_state_to_robotwin_action(state: np.ndarray) -> np.ndarray:
    """Convert one EEF state to RoboTwin's flat 16D ee action."""
    value = np.asarray(state, dtype=np.float32).reshape(-1)
    if value.shape != (ACTION_DIM,):
        raise ValueError(f"expected EEF state shaped [{ACTION_DIM}], got {value.shape}")
    return np.concatenate(
        (value[:3], rpy_to_quat_wxyz(value[3:6]), value[6:7], value[7:10], rpy_to_quat_wxyz(value[10:13]), value[13:14])
    ).astype(np.float32)


def eef_state_vector_from_observation(obs: dict[str, Any]) -> np.ndarray:
    """Read RoboTwin's official packed EEF observation, then map rotation to RPY."""
    from XPolicyLab.utils.process_data import pack_robot_state

    packed = pack_robot_state(obs, "ee", {"arm_dim": [7, 7], "ee_dim": [1, 1]}, source_type="obs")
    return packed_robotwin_ee_to_state(packed)


def packed_robotwin_ee_to_state(packed: np.ndarray) -> np.ndarray:
    """Map RoboTwin's 16D xyz+quaternion+gripper packing to model 14D RPY."""
    values = np.asarray(packed, dtype=np.float32)
    if values.shape[-1] != 16:
        raise ValueError(f"expected RoboTwin packed EEF last dimension 16, got {values.shape}")
    rows = values.reshape(-1, 16)
    result = np.empty((len(rows), ACTION_DIM), dtype=np.float32)
    for source, target in ((0, 0), (8, 7)):
        result[:, target : target + 3] = rows[:, source : source + 3]
        result[:, target + 3 : target + 6] = np.stack(
            [quat_to_rpy_wxyz(quat) for quat in rows[:, source + 3 : source + 7]]
        )
        result[:, target + 6] = rows[:, source + 7]
    return result.reshape((*values.shape[:-1], ACTION_DIM))


def quat_to_rpy_wxyz(quat: np.ndarray) -> np.ndarray:
    return _matrix_rpy(_quat_matrix(quat)).astype(np.float32)
