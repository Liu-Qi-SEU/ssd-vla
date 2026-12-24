"""Small deterministic model and data helpers used by the SSD-VLA unit tests."""

import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch
from torch import nn
import yaml

from dream_robotwin.data.action_contract import ACTION_CONTRACT_METADATA
from dream_robotwin.data.chunk_start_action import ACTION_CONTRACT_METADATA as CHUNK_START_METADATA


class TinyVLA(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(100, 8)
        self.embed.weight.requires_grad_(False)
        self.output = nn.Linear(8, 30)

    def get_input_embeddings(self):
        return self.embed

    def forward(self, features):
        return self.output(features)


def predict(vla, codec, batch, features, device, projector):
    del batch, device, projector
    return codec.tape.field_logits(vla(features)[..., :len(codec.tape.union)])


_DATA_ROOTS = {}


def load_test_method(path):
    """Load a real method config against a tiny synthetic, internally valid manifest."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    threshold = (
        float(raw["translation_still_threshold_m"]),
        float(raw["rotation_still_threshold_rad"]),
        raw.get("action_space"),
    )
    if threshold not in _DATA_ROOTS:
        root = Path(tempfile.mkdtemp(prefix="ssd-vla-test-data-"))
        episode_ids = [f"episode_{index:03d}" for index in range(50)]
        manifest = {
            "dataset_name": "ssd_vla_unit_test",
            "training_protocol": "all50_no_holdout_v1",
            "task_mode": "single_arm",
            "episodes": [{"id": item} for item in episode_ids],
            "train": episode_ids,
            "val": [],
            "still_threshold_audit": {
                "method": "geometric_midpoint_between_train_inactive_max_and_active_min_nonzero",
                "thresholds": {"translation_m": threshold[0], "rotation_rad": threshold[1]},
                "train": {
                    "active": {"target_slots": 1250},
                    "inactive": {
                        "target_slots": 1250,
                        "translation_still": 1250,
                        "rotation_still": 1250,
                    },
                },
            },
        }
        manifest_bytes = json.dumps(manifest, sort_keys=True).encode()
        contract = CHUNK_START_METADATA if threshold[2] == "eef_chunk_start_xyz_rotvec_absolute_gripper_14d" else ACTION_CONTRACT_METADATA
        mask = [True] * 6 + [False] + [True] * 6 + [False]
        low = [-1.0] * 6 + [0.0] + [-1.0] * 6 + [0.0]
        high = [1.0] * 6 + [1.0] + [1.0] * 6 + [1.0]
        statistics = {
            "action_contract": contract,
            "action": {"mask": mask, "min": low, "max": high},
            "num_trajectories": 50,
            "num_transitions": 50,
            "split_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        }
        root.mkdir(parents=True, exist_ok=True)
        (root / "split_manifest.json").write_bytes(manifest_bytes)
        (root / "train_statistics.json").write_text(json.dumps(statistics, sort_keys=True))
        _DATA_ROOTS[threshold] = root
    os.environ["SSD_VLA_DATA_ROOT"] = str(_DATA_ROOTS[threshold])

    from dream_robotwin.soft_feedback.config import load_method
    return load_method(path)
