from __future__ import annotations

import sys
import os
from pathlib import Path

import numpy as np
import pytest

from dream_robotwin.data.action_contract import (
    center_motion_bounds_on_zero,
    decode_relative_eef_actions,
    encode_relative_eef_action_chunks,
    robotwin_aloha_eef_relative_action_transform,
)
from dream_robotwin.data.pose import rpy_to_quat_wxyz


def _same_rotation(left: np.ndarray, right: np.ndarray) -> None:
    a, b = rpy_to_quat_wxyz(left), rpy_to_quat_wxyz(right)
    assert abs(float(np.dot(a, b))) > 1 - 1e-5


def test_relative_rotation_survives_euler_branch_change_and_gripper_is_absolute() -> None:
    start = np.array(
        [0.1, 0.2, 0.3, 0.0, np.pi / 2 - 0.01, 0.0, 1.0, -0.1, 0.2, 0.3, 0.2, -0.3, 0.4, 1.0], dtype=np.float32
    )
    targets = np.repeat(start[None], 2, axis=0)
    targets[0, 0] += 0.02
    targets[0, 3:6] = [np.pi, np.pi / 2 - 0.01, np.pi]
    targets[0, 6] = 0.0
    targets[1, 7] -= 0.03
    targets[1, 13] = 0.0
    encoded = encode_relative_eef_action_chunks(targets[None], start[None])[0]
    assert np.linalg.norm(encoded[0, 3:6]) < 0.05
    np.testing.assert_array_equal(encoded[:, 6], targets[:, 6])
    np.testing.assert_array_equal(encoded[:, 13], targets[:, 13])
    decoded = decode_relative_eef_actions(encoded, start)
    np.testing.assert_allclose(decoded[:, [0, 1, 2, 6, 7, 8, 9, 13]], targets[:, [0, 1, 2, 6, 7, 8, 9, 13]], atol=1e-6)
    for step in range(len(targets)):
        _same_rotation(decoded[step, 3:6], targets[step, 3:6])
        _same_rotation(decoded[step, 10:13], targets[step, 10:13])


def test_tensorflow_training_transform_matches_numpy_contract() -> None:
    tf = pytest.importorskip("tensorflow")
    starts = np.array([[0.1, 0.2, 0.3, 0.0, 1.55, 0.0, 1.0, -0.1, 0.2, 0.3, 0.2, -0.3, 0.4, 1.0]], dtype=np.float32)
    targets = np.repeat(starts[:, None], 3, axis=1)
    targets[0, 0, 3:6] = [np.pi, 1.55, np.pi]
    targets[0, 1, :3] += [0.03, -0.01, 0.02]
    targets[0, 1:, 6] = 0.0
    traj = {
        "action": tf.convert_to_tensor(targets),
        "observation": {"proprio": tf.convert_to_tensor(starts[:, None])},
    }
    actual = robotwin_aloha_eef_relative_action_transform(traj)["action"].numpy()
    expected = encode_relative_eef_action_chunks(targets, starts)
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_signed_motion_bounds_map_zero_to_a_discrete_bin_center() -> None:
    low = np.array([-0.1] * 6 + [0.0] + [-0.1] * 6 + [0.0])
    high = np.array([0.3] * 6 + [1.0] + [0.3] * 6 + [1.0])
    centered = center_motion_bounds_on_zero({"min": low.tolist(), "max": high.tolist()})
    lo, hi = np.array(centered["min"]), np.array(centered["max"])
    for offset in (0, 7):
        np.testing.assert_allclose(lo[offset : offset + 6], -hi[offset : offset + 6])
    np.testing.assert_array_equal(lo[[6, 13]], low[[6, 13]])
    np.testing.assert_array_equal(hi[[6, 13]], high[[6, 13]])
    bins = np.linspace(-1, 1, 256)
    assert 0.0 in (bins[:-1] + bins[1:]) / 2


def test_official_normalizer_preserves_constant_open_gripper_and_zero_motion(monkeypatch) -> None:
    tf = pytest.importorskip("tensorflow")
    root = Path(__file__).resolve().parents[2]
    backend = Path(os.environ.get("DREAM_VLX_ROOT", root.parent / "external/Dream-VLX-Native")) / "vla"
    if not backend.is_dir():
        pytest.skip("Dream-VLX backend source is not included in this repository")
    monkeypatch.syspath_prepend(str(backend))
    monkeypatch.setattr(sys, "argv", ["pytest", "--aloha"])
    from prismatic.vla.datasets.rlds.utils.data_utils import NormalizationType, normalize_action_and_proprio

    # Right arm and gripper never move; left gripper closes then opens.
    starts = np.zeros((1, 14), dtype=np.float32)
    starts[:, [6, 13]] = 1.0
    targets = np.repeat(starts[:, None], 3, axis=1)
    targets[0, :, 6] = [0, 0.4, 1]
    actions = encode_relative_eef_action_chunks(targets, starts)
    raw = {"min": actions.min(axis=(0, 1)), "max": actions.max(axis=(0, 1))}
    # JSON statistics become float64 arrays, while RLDS actions are float32.
    bounds = {k: np.asarray(v, dtype=np.float64) for k, v in center_motion_bounds_on_zero(raw).items()}
    bounds["mask"] = np.array([True] * 6 + [False] + [True] * 6 + [False])
    proprio = {"min": np.zeros(14, dtype=np.float32), "max": np.ones(14, dtype=np.float32)}
    result = normalize_action_and_proprio(
        {"action": tf.constant(actions), "observation": {"proprio": tf.constant(starts)}},
        {"action": bounds, "proprio": proprio},
        NormalizationType.BOUNDS,
    )["action"].numpy()
    np.testing.assert_array_equal(result[..., [6, 13]], targets[..., [6, 13]])
    motion = [i for i in range(14) if i not in (6, 13)]
    np.testing.assert_array_equal(result[..., motion], 0.0)
