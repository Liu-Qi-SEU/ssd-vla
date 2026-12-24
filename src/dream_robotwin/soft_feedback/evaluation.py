"""Checkpoint loading and raw held-out observations, without target clipping."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from dream_robotwin.data.action_contract import decode_relative_eef_actions, encode_relative_eef_action_chunks
from dream_robotwin.data import chunk_start_action

from .config import digest
from .runtime import load_codec


def load_policy(checkpoint, base_checkpoint, backend, device):
    sys.path.insert(0, str(backend))
    if "aloha" not in " ".join(sys.argv).lower():
        sys.argv.append("--aloha")
    from dreamvla.configuration_dreamvl import DreamVLAConfig
    from dreamvla.modeling_dreamvl import DreamVLAForActionPrediction
    from peft import PeftModel
    from prismatic.models.projectors import ProprioProjector
    from transformers import AutoProcessor

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(checkpoint, trust_remote_code=True, local_files_only=True)
    codec = load_codec(processor.tokenizer, checkpoint, backbone=base_checkpoint)
    statistics = json.loads((checkpoint / "dataset_statistics.json").read_text())[codec.config["dataset_name"]]
    if statistics["action"] != codec.config["action_bounds"]:
        raise ValueError("Checkpoint action scales differ from method metadata")
    config = DreamVLAConfig.from_pretrained(base_checkpoint, n_action_bins=256, norm_stats={}, local_files_only=True)
    config._attn_implementation = config.vision_config._attn_implementation = "sdpa"
    base = DreamVLAForActionPrediction.from_pretrained(
        base_checkpoint, config=config, torch_dtype=dtype, low_cpu_mem_usage=True,
        local_files_only=True, attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(base, checkpoint / "lora_adapter", local_files_only=True).to(device).eval()
    weights = list(checkpoint.glob("proprio_projector--*_checkpoint.pt"))
    if len(weights) != 1:
        raise ValueError("Expected exactly one proprio projector checkpoint")
    state = torch.load(weights[0], map_location="cpu", weights_only=True)
    projector = ProprioProjector(llm_dim=config.hidden_size, proprio_dim=14)
    projector.load_state_dict({key.removeprefix("module."): value for key, value in state.items()})
    projector = projector.to(device=device, dtype=dtype).eval()
    return model, processor, codec, projector, statistics


def validation_anchors(data_root, codec, anchors_per_episode=16):
    """Yield current RGB/state and raw future physical targets from the fixed val shard."""
    import dlimp as dl
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    manifest_path = Path(data_root) / "split_manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    if digest(manifest_bytes) != codec.config["split_sha256"]:
        raise ValueError("Validation data does not match checkpoint episode split")
    manifest = json.loads(manifest_bytes)
    expected, seen = set(manifest["val"]), set()
    output_id_to_source_id = {row["numeric_id"]: row["id"] for row in manifest["episodes"]
                              if "numeric_id" in row}
    directory = Path(data_root) / manifest["dataset_name"] / "0.1.0"
    for shard in sorted(directory.glob("*-val.tfrecord-*")):
        for serialized in tf.compat.v1.io.tf_record_iterator(str(shard)):
            features = tf.train.Example.FromString(serialized).features.feature
            states = np.asarray(features["steps/observation/state"].float_list.value, np.float32).reshape(-1, 14)
            targets = np.asarray(features["steps/action"].float_list.value, np.float32).reshape(-1, 14)
            language = list(features["steps/language_instruction"].bytes_list.value)
            numeric_id = hashlib.sha256(states.tobytes() + targets.tobytes()).hexdigest()
            episode = output_id_to_source_id.get(numeric_id)
            if episode is None:
                episode = hashlib.sha256(states.tobytes() + targets.tobytes() + b"\0".join(language)).hexdigest()
            if episode not in expected or episode in seen:
                raise ValueError("Validation shard contains an unexpected or repeated episode")
            seen.add(episode)
            valid = len(targets) - 24
            indices = np.unique(np.linspace(0, valid - 1, min(anchors_per_episode, valid)).astype(int))
            for index in indices:
                encoder = (chunk_start_action.encode_chunk_start_eef_action_chunks
                    if codec.config.get('action_contract', {}).get('id') == chunk_start_action.ACTION_CONTRACT_ID
                    else encode_relative_eef_action_chunks)
                physical = encoder(targets[None, index:index + 25], states[None, index])[0]
                observation = {"proprio": states[index:index + 1]}
                for source, target in (("cam_high", "image_primary"), ("cam_left_wrist", "image_left_wrist"),
                                       ("cam_right_wrist", "image_right_wrist")):
                    encoded = features[f"steps/observation/{source}"].bytes_list.value[index]
                    image = tf.io.decode_image(encoded, expand_animations=False, dtype=tf.uint8)
                    observation[target] = dl.transforms.resize_image(image, size=(224, 224)).numpy()[None]
                yield episode, int(index), dict(observation=observation,
                                                task={"language_instruction": language[index]},
                                                dataset_name=manifest["dataset_name"].encode(), action=physical)
    if seen != expected:
        raise ValueError("Validation split is incomplete")


def action_metrics(prediction, target, start, representation):
    """Metrics share the training readout, but retain all out-of-radius targets."""
    from scipy.spatial.transform import Rotation

    prediction, target = np.asarray(prediction), np.asarray(target)
    prediction = representation.canonicalize_actions(torch.from_numpy(prediction)[None])[0].cpu().numpy()
    target = representation.canonicalize_actions(torch.from_numpy(target)[None])[0].cpu().numpy()
    scales = np.array(([representation.translation_radius] * 3 + [representation.rotation_radius] * 3 + [1.]) * 2)
    result = {}
    decoder = (chunk_start_action.decode_chunk_start_eef_actions
        if getattr(representation, 'action_contract_id', None) == chunk_start_action.ACTION_CONTRACT_ID
        else decode_relative_eef_actions)
    predicted_pose = decoder(prediction, start)
    target_pose = decoder(target, start)
    for label, length in (("first", 1), ("prefix16", 16), ("full25", 25)):
        error = prediction[:length] - target[:length]
        result[f"{label}/normalized_mse"] = float(np.square(error / scales).mean())
        for arm, offset in (("left", 0), ("right", 7)):
            prefix = f"{label}/{arm}"
            translation_error = np.linalg.norm(error[:, offset:offset + 3], axis=-1)
            result[f"{prefix}/translation_mm"] = float(translation_error.mean() * 1000)
            result[f"{prefix}/rotation_rad"] = float(np.linalg.norm(error[:, offset + 3:offset + 6], axis=-1).mean())
            result[f"{prefix}/gripper_mae"] = float(np.abs(error[:, offset + 6]).mean())
            true_motion = np.linalg.norm(target[:length, offset:offset + 3], axis=-1)
            still = true_motion == 0
            result[f"{prefix}/still_count"] = int(still.sum())
            if still.any():
                result[f"{prefix}/still_drift_mm"] = float(np.linalg.norm(
                    prediction[:length, offset:offset + 3][still], axis=-1).mean() * 1000)
            if (~still).any():
                result[f"{prefix}/moving_magnitude_bias_mm"] = float((np.linalg.norm(
                    prediction[:length, offset:offset + 3][~still], axis=-1) - true_motion[~still]).mean() * 1000)
            endpoint = predicted_pose[length - 1] - target_pose[length - 1]
            result[f"{prefix}/endpoint_translation_mm"] = float(np.linalg.norm(endpoint[offset:offset + 3]) * 1000)
            predicted_r = Rotation.from_euler("xyz", predicted_pose[length - 1, offset + 3:offset + 6])
            target_r = Rotation.from_euler("xyz", target_pose[length - 1, offset + 3:offset + 6])
            result[f"{prefix}/endpoint_rotation_rad"] = float((target_r.inv() * predicted_r).magnitude())
    return result


def aggregate(records):
    """Average anchors within episode before averaging episodes; do not treat frames as independent."""
    result = {}
    for call in sorted({row["call"] for row in records}):
        rows = [row for row in records if row["call"] == call]
        per_episode = {}
        for episode in sorted({row["episode"] for row in rows}):
            selected = [row for row in rows if row["episode"] == episode]
            keys = set().union(*(row["metrics"] for row in selected))
            per_episode[episode] = {key: float(np.mean([row["metrics"][key] for row in selected
                                                        if key in row["metrics"]])) for key in sorted(keys)}
        keys = set().union(*per_episode.values())
        mean = {key: float(np.mean([row[key] for row in per_episode.values() if key in row])) for key in sorted(keys)}
        result[str(call)] = dict(episode_mean=mean, per_episode=per_episode, anchors=len(rows))
    return result
