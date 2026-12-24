"""Fail before model loading if the stored data or decoder statistics are incompatible."""

import hashlib
import json
from pathlib import Path

import numpy as np

from dream_robotwin.data.action_contract import ACTION_CONTRACT_METADATA, ACTION_DIM
from dream_robotwin.data.chunk_start_action import ACTION_CONTRACT_METADATA as CHUNK_START_METADATA
from dream_robotwin.data.piper_action import (SOURCE_SCHEMA_ID as PIPER_SOURCE_SCHEMA_ID,
    ACTION_CONTRACT_METADATA as PIPER_ACTION_CONTRACT_METADATA, TRAINING_PROTOCOL as PIPER_PROTOCOL,
    DUAL_PIPER_20261129_PROTOCOL)
from dream_robotwin.data.pose import SOURCE_SCHEMA_ID
from dream_robotwin.data.libero_action import (
    SOURCE_SCHEMA_ID as LIBERO_SOURCE_SCHEMA_ID,
    ACTION_CONTRACT_METADATA as LIBERO_ACTION_CONTRACT_METADATA,
)


def validate_rlds_sources(root: Path, dataset_names: list[str]) -> int:
    """Validate task reports, or a merged view and every referenced task report."""
    checked = 0
    for name in dataset_names:
        directory = root / name / "0.1.0"
        report_path = directory / "conversion_report.json"
        if report_path.is_file():
            report = json.loads(report_path.read_text())
            libero = (report.get("eef_source_schema") == LIBERO_SOURCE_SCHEMA_ID
                      and report.get("action_contract") == LIBERO_ACTION_CONTRACT_METADATA
                      and (report.get("episodes") == 50 or (
                          report.get("training_protocol") in (
                              'libero_goal10_all50_no_holdout_v1', 'libero_suite_all50_no_holdout_v1')
                          and report.get("episodes") == 500
                          and len(report.get('tasks', [])) == 10
                          and len({row['task'] for row in report['tasks']}) == 10
                          and all(row['episodes'] == 50 for row in report['tasks'])))
                      and report.get("max_action_roundtrip_error", 1) < 1e-6)
            piper = (report.get("eef_source_schema") == PIPER_SOURCE_SCHEMA_ID
                     and report.get("action_contract") == PIPER_ACTION_CONTRACT_METADATA
                     and report.get("training_protocol") in (PIPER_PROTOCOL, DUAL_PIPER_20261129_PROTOCOL)
                     and report.get("episodes") == 52
                     and report.get("max_action_roundtrip_error", 1) < 1e-5)
            if piper and report.get('training_protocol') == DUAL_PIPER_20261129_PROTOCOL:
                capture = report.get('source_capture_metadata', {})
                piper = (report.get('frames') == 10637 and report.get('candidate_windows') == 9389
                         and capture.get('follower_gripper_range_raw') == {'follower1': 100000, 'follower2': 100000}
                         and capture.get('fps') == 15 and capture.get('width') == 640 and capture.get('height') == 480)
            if report.get("status") != "verified" or (report.get("eef_source_schema") != SOURCE_SCHEMA_ID and not libero and not piper):
                raise ValueError(f"RLDS must contain verified recorded absolute EEF targets: {report_path}")
            checked += 1
            continue
        manifest_path = directory / "merge_manifest.json"
        if not manifest_path.is_file():
            raise ValueError(f"RLDS source schema is unverified (14D alone does not imply EEF): {directory}")
        manifest = json.loads(manifest_path.read_text())
        index_path = Path(manifest["source_index"])
        payload = index_path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != manifest.get("source_index_sha256"):
            raise ValueError(f"merged RLDS source index has changed: {manifest_path}")
        index = json.loads(payload)
        if index.get("provenance", {}).get("eef_source_schema") != SOURCE_SCHEMA_ID:
            raise ValueError(f"merged RLDS source is not recorded EEF: {index_path}")
        tasks = index["tasks"]
        if manifest.get("dataset_name") != name or len(tasks) != manifest.get("task_count"):
            raise ValueError(f"merged RLDS task/name mismatch: {manifest_path}")
        checked += validate_rlds_sources(index_path.parent, [task["dataset_name"] for task in tasks.values()])
    return checked


def validate_action_statistics(dataset_stats: dict) -> None:
    """Check the actual decoder fields, not just an action-contract name."""
    if dataset_stats.get("action_contract") not in (ACTION_CONTRACT_METADATA, LIBERO_ACTION_CONTRACT_METADATA, PIPER_ACTION_CONTRACT_METADATA, CHUNK_START_METADATA):
        raise ValueError("checkpoint action contract does not match Dream-RoboTwin")
    stats = dataset_stats.get("action", {})
    mask = np.asarray(stats.get("mask", []), dtype=bool)
    expected_mask = np.array([True] * 6 + [False] + [True] * 6 + [False])
    if not np.array_equal(mask, expected_mask):
        raise ValueError("action normalization mask must preserve both absolute grippers")
    low = np.asarray(stats.get("min", []), dtype=np.float64)
    high = np.asarray(stats.get("max", []), dtype=np.float64)
    if low.shape != (ACTION_DIM,) or high.shape != (ACTION_DIM,) or not np.isfinite([low, high]).all():
        raise ValueError("action bounds must be finite 14D arrays")
    if np.any(low > high):
        raise ValueError("action min exceeds max")
    if np.any(high[mask] <= 0) or not np.allclose(low[mask], -high[mask], rtol=1e-6, atol=1e-9):
        raise ValueError("motion bounds must be symmetric about zero")
    if np.any(low[~mask] < -1e-6) or np.any(high[~mask] > 1 + 1e-6):
        raise ValueError("absolute gripper statistics must lie in [0,1]")
