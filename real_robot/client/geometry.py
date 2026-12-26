"""Piper X flange geometry. SDK order is right, left; policy order is left, right."""

import numpy as np
from joint_scale import RAW_HIGH, RAW_LOW, PIPER_HIGH, PIPER_LOW


def rotation_matrix(v):
    # Rodrigues formula for a local rotation vector, including the zero limit.
    x, y, z = v
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    angle = np.linalg.norm(v)
    return (
        np.eye(3) + np.sinc(angle / np.pi) * skew + 0.5 * np.sinc(angle / (2 * np.pi)) ** 2 * (skew @ skew)
    )


def rpy_matrix(rpy):
    rx, ry, rz = (rotation_matrix(v) for v in np.diag(rpy))
    return rz @ ry @ rx


def check_decoding(raw, poses, initial):
    xyz = initial[:3] + np.cumsum(raw[:, :3], axis=0)
    rot = rpy_matrix(initial[3:6])
    differences = []
    for step, pose in zip(raw, poses):
        rot = rot @ rotation_matrix(step[3:6])
        differences.append(np.max(np.abs(rot - rpy_matrix(pose[3:6]))))
    errors = dict(
        xyz_m=float(np.max(np.abs(xyz - poses[:, :3]))),
        rotation_matrix=float(max(differences)),
        gripper=float(np.max(np.abs(raw[:, 6] - poses[:, 6]))),
    )
    if any(not np.isfinite(v) or v > 1e-5 for v in errors.values()):
        raise ValueError(f"末端增量与解码后的位置、旋转或夹爪不一致 {errors}")
    return errors


def link6(vector, fk, *, commanded, allow_outside_feedback=False):
    """Recreate training inputs. Feedback is continuous, commands are truncated on the wire."""
    v = np.asarray(vector, dtype=np.float64)
    if v.shape != (14,) or not np.all(np.isfinite(v)):
        raise ValueError("原始关节向量无效或越界")
    outside = (v < PIPER_LOW) | (v > PIPER_HIGH)
    if (outside if commanded or not allow_outside_feedback else outside[6::7]).any():
        raise ValueError("原始关节向量无效或越界")
    result = []
    for arm in v.reshape(2, 7)[::-1]:
        raw = (arm[:6] + 100) / 200 * (RAW_HIGH - RAW_LOW) + RAW_LOW
        gripper = arm[6] / 100
        if commanded:
            raw = np.trunc(raw)
            scale = 100000
            gripper = np.trunc(gripper * scale) / scale
        pose = np.asarray(fk.CalFK(np.deg2rad(raw / 1000))[-1], dtype=np.float64)
        result.extend([*(pose[:3] / 1000), *np.deg2rad(pose[3:6]), gripper])
    return np.asarray(result)
