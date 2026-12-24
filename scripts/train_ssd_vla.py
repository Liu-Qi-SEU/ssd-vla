#!/usr/bin/env python3
"""Register the SSD-VLA RLDS dataset and dispatch Dream's official trainer."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import runpy
import sys
from datetime import datetime
from pathlib import Path

import yaml

FLOW_MATCHING = "official_dream_flow_matching"
DISCRETE_DIFFUSION = "official_dream_discrete_diffusion"
DECIMAL_D3PM = "dream_vl_decimal_d3pm"
BASIS_D3PM = "native_basis_d3pm"
SOFT_FEEDBACK = "native_soft_feedback"


def training_objective(config: dict) -> str:
    objective = config["method_config"].get("objective")
    if objective not in {FLOW_MATCHING, DISCRETE_DIFFUSION, DECIMAL_D3PM, BASIS_D3PM, SOFT_FEEDBACK}:
        raise ValueError(f"unsupported Dream training objective: {objective!r}")
    return objective


def required_checkpoint_files(step: int, objective: str, use_proprio: bool = True) -> tuple[str, ...]:
    required = ["lora_adapter/adapter_model.safetensors", "lora_adapter/adapter_config.json"]
    if use_proprio:
        required.append(f"proprio_projector--{step}_checkpoint.pt")
    if objective == FLOW_MATCHING:
        required.extend((f"action_head--{step}_checkpoint.pt", f"noisy_action_projector--{step}_checkpoint.pt"))
    elif objective == DECIMAL_D3PM:
        required.append("decimal_d3pm.json")
    elif objective == BASIS_D3PM:
        required.append("basis_vla.json")
    elif objective == SOFT_FEEDBACK:
        required.extend(("soft_feedback.json", "train_statistics.json", "split_manifest.json"))
    elif objective != DISCRETE_DIFFUSION:
        raise ValueError(f"unsupported Dream training objective: {objective!r}")
    return tuple(required)


def checkpoint_matches_training_objective(checkpoint_dir: Path, step: int, objective: str) -> bool:
    if (checkpoint_dir / "soft_feedback.json").exists() != (objective == SOFT_FEEDBACK):
        return False
    if objective == SOFT_FEEDBACK:
        try:
            saved = json.loads((checkpoint_dir / "soft_feedback.json").read_text())
            if saved.get('format_version') in (8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18):
                from dream_robotwin.soft_feedback.config import validate_refinement
                validate_refinement(saved['method'])
                expected = dict(saved['method']['refinement'], full_mask_ratio=saved['method']['full_mask_ratio'])
                if json.loads((checkpoint_dir / 'refinement_config.json').read_text()) != expected:
                    return False
            if saved.get("format_version") in (3, 4, 5, 6, 7):
                if not (checkpoint_dir / "transparency_config.json").is_file():
                    return False
                if (saved["method"]["feedback"] == "soft_mask"
                        and not (checkpoint_dir / "transparency_head.pt").is_file()):
                    return False
        except (OSError, ValueError, KeyError):
            return False
    decimal_marker = (checkpoint_dir / "decimal_d3pm.json").exists()
    if decimal_marker != (objective == DECIMAL_D3PM):
        return False
    if (checkpoint_dir / "basis_vla.json").exists() != (objective == BASIS_D3PM):
        return False
    marker = checkpoint_dir / "tweedie_config.json"
    if marker.exists():
        return False
    if objective in {DISCRETE_DIFFUSION, DECIMAL_D3PM, BASIS_D3PM, SOFT_FEEDBACK}:
        return not any(
            (checkpoint_dir / f"{component}--{step}_checkpoint.pt").exists()
            for component in ("action_head", "noisy_action_projector")
        )
    return True


def log_startup(message: str) -> None:
    """Emit a timestamped marker around otherwise silent startup phases."""
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    print(f"[SSD-VLA startup {timestamp}] {message}", flush=True)


def load_config(path: Path) -> dict:
    path = path.resolve()
    root = next((parent for parent in path.parents if (parent / "pyproject.toml").is_file()), None)
    if root is None:
        raise ValueError(f"Could not locate the SSD-VLA project root for config: {path}")

    def expand_environment(value):
        if isinstance(value, dict):
            return {key: expand_environment(item) for key, item in value.items()}
        if isinstance(value, list):
            return [expand_environment(item) for item in value]
        if isinstance(value, str):
            pattern = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

            def replace(match):
                name = match.group(1)
                if name not in os.environ:
                    raise ValueError(f"Required environment variable is not set: {name}")
                return os.environ[name]

            return pattern.sub(replace, value)
        return value

    config = expand_environment(yaml.safe_load(path.read_text()) or {})
    config["method_config_path"] = str((root / config["method_config"]).resolve())
    for key in ("backbone_config", "method_config"):
        config_path = (root / config[key]).resolve()
        config[key] = expand_environment(yaml.safe_load(config_path.read_text()) or {})
    return config


def action_contract_spec(contract_id: str) -> tuple[dict, str, object, list[bool], list[bool]]:
    from dream_robotwin.data import action_contract as contract
    from dream_robotwin.data import libero_action
    from dream_robotwin.data import chunk_start_action

    if contract_id == chunk_start_action.ACTION_CONTRACT_ID:
        return (chunk_start_action.ACTION_CONTRACT_METADATA, chunk_start_action.ACTION_SPACE,
                chunk_start_action.robotwin_aloha_eef_chunk_start_action_transform,
                [True] * 6 + [False] + [True] * 6 + [False],
                [False] * 6 + [True] + [False] * 6 + [True])

    if contract_id == libero_action.ACTION_CONTRACT_ID:
        return (libero_action.ACTION_CONTRACT_METADATA, contract.ACTION_SPACE,
                libero_action.physical_delta_chunk_transform,
                [True] * 6 + [False] + [True] * 6 + [False],
                [False] * 6 + [True] + [False] * 6 + [True])

    from dream_robotwin.data import piper_action
    if contract_id == piper_action.ACTION_CONTRACT_ID:
        return (piper_action.ACTION_CONTRACT_METADATA, contract.ACTION_SPACE,
                contract.robotwin_aloha_eef_relative_action_transform,
                [True] * 6 + [False] + [True] * 6 + [False],
                [False] * 6 + [True] + [False] * 6 + [True])

    if contract_id != contract.ACTION_CONTRACT_ID:
        raise ValueError(f"unsupported RoboTwin action contract: {contract_id!r}")
    return (
        contract.ACTION_CONTRACT_METADATA,
        contract.ACTION_SPACE,
        contract.robotwin_aloha_eef_relative_action_transform,
        [True] * 6 + [False] + [True] * 6 + [False],
        [False] * 6 + [True] + [False] * 6 + [True],
    )


def comb01_components(root: Path, dataset_name: str, names: list[str] | None) -> list[dict]:
    """Read the same valid-window prior as the original held-object run."""
    manifest = json.loads((root / 'split_manifest.json').read_text())
    if manifest.get('training_protocol') != 'task1_held_centered_v2_equal_pairs_equal_layouts_target90_10_all120_no_holdout_v1':
        return []
    components = manifest['components']
    if (manifest['dataset_name'] != dataset_name or manifest['balance_weights'] is not False
            or len(components) != 12 or [c['name'] for c in components] != names):
        raise ValueError('Comb01 requires the twelve ordered mixture components in the manifest')
    shared = json.loads((root / 'train_statistics.json').read_text())
    for component in components:
        stats = json.loads((root / component['name'] / '0.1.0/train_statistics.json').read_text())
        if any(stats[key] != shared[key] for key in ('action', 'proprio')):
            raise ValueError('Comb01 components must use the same action and proprioception scales')
    return components


def register_comb01(root: Path, dataset_name: str, components: list[dict]) -> None:
    import copy
    import numpy as np
    from prismatic.vla.datasets import datasets
    from prismatic.vla.datasets.rlds.oxe.configs import OXE_DATASET_CONFIGS
    from prismatic.vla.datasets.rlds.oxe.mixtures import OXE_NAMED_MIXTURES

    weights = {c['name']: c['weight'] for c in components}
    expected = {c['name']: c['probability'] for c in components}
    for name in weights:
        OXE_DATASET_CONFIGS[name]['dataset_statistics'] = str(root / name / '0.1.0/train_statistics.json')
    OXE_DATASET_CONFIGS[dataset_name] = copy.deepcopy(OXE_DATASET_CONFIGS[components[0]['name']])
    OXE_DATASET_CONFIGS[dataset_name]['dataset_statistics'] = str(root / 'train_statistics.json')
    OXE_NAMED_MIXTURES[dataset_name] = list(weights.items())
    original = datasets.make_interleaved_dataset

    def interleave(**kwargs):
        names = [d['name'] for d in kwargs['dataset_kwargs_list']]
        if not set(names).intersection(weights):
            return original(**kwargs)
        if len(names) != len(weights) or set(names) != set(weights):
            raise ValueError('Incomplete Comb01 mixture')
        # The backend otherwise multiplies probabilities by the component frame counts.
        kwargs['balance_weights'] = False
        stream, length, stats = original(**kwargs)
        np.testing.assert_allclose(stream.sample_weights, [expected[n] for n in names], rtol=1e-12, atol=1e-12)
        shared = json.loads((root / 'train_statistics.json').read_text())
        for name in names:
            for field in ('action', 'proprio'):
                for key, value in shared[field].items():
                    np.testing.assert_array_equal(stats[name][field][key], value)
        stats[dataset_name] = shared
        return stream, length, stats

    datasets.make_interleaved_dataset = interleave


def register_dataset(
    dream_root: Path,
    dataset_name: str,
    dataset_names: list[str] | None = None,
    action_contract_id: str | None = None,
) -> None:
    log_startup("loading Dream RLDS registration modules")
    sys.path.insert(0, str(dream_root))
    from dream_robotwin.data.action_contract import (
        ACTION_CONTRACT_ID,
        center_motion_bounds_on_zero,
    )
    from dream_robotwin.data.pose import (
        robotwin_aloha_eef_standardize,
    )

    metadata, _, transform, normalization_mask, absolute_mask = action_contract_spec(
        action_contract_id or ACTION_CONTRACT_ID
    )
    from prismatic.vla.datasets.rlds.oxe.configs import (
        OXE_DATASET_CONFIGS,
        ActionEncoding,
        StateEncoding,
    )
    from prismatic.vla.datasets.rlds.oxe.mixtures import OXE_NAMED_MIXTURES
    from prismatic.vla.datasets.rlds.oxe.transforms import (
        OXE_STANDARDIZATION_TRANSFORMS,
    )
    log_startup("Dream RLDS registration modules loaded")

    dataset_names = dataset_names or [dataset_name]
    for registered_name in dataset_names:
        OXE_DATASET_CONFIGS[registered_name] = {
            "image_obs_keys": {
                "primary": "cam_high",
                "secondary": None,
                "left_wrist": "cam_left_wrist",
                "right_wrist": "cam_right_wrist",
            },
            "depth_obs_keys": {
                "primary": None,
                "secondary": None,
                "left_wrist": None,
                "right_wrist": None,
            },
            "state_obs_keys": ["state"],
            # Dream has no bimanual EEF enum. This encoding selects its 14D
            # shape; the RLDS fields and action_contract are recorded EEF.
            "state_encoding": StateEncoding.POS_EULER,
            "action_encoding": ActionEncoding.JOINT_POS_BIMANUAL,
            "action_normalization_mask": normalization_mask,
            "absolute_action_mask": absolute_mask,
            "action_chunk_transform_fn": transform,
            "action_contract": metadata,
        }
        OXE_STANDARDIZATION_TRANSFORMS[registered_name] = robotwin_aloha_eef_standardize
        if metadata["id"] == "libero_osc_world_delta_local_rotvec_right_slot_v1":
            OXE_DATASET_CONFIGS[registered_name]["image_obs_keys"]["left_wrist"] = None
        if metadata["id"] in (ACTION_CONTRACT_ID, "libero_osc_world_delta_local_rotvec_right_slot_v1",
                              "piper_sdk_fk_per_arm_base_adjacent_xyz_local_rotvec_v1",
                              "robotwin_aloha_recorded_eef_chunk_start_xyz_rotvec_absolute_gripper"):
            OXE_DATASET_CONFIGS[registered_name]["action_statistics_transform_fn"] = center_motion_bounds_on_zero
    OXE_NAMED_MIXTURES[dataset_name] = [(name, 1.0) for name in dataset_names]
    log_startup(f"registered Dream RLDS mixture {dataset_name}")


def official_args(config: dict) -> list[str]:
    backbone, method = config["backbone_config"], config["method_config"]
    objective = training_objective(config)
    training = config["training"]
    rlds = config["rlds"]
    resume = training.get("resume", False)
    resume_step = training.get("resume_step")
    resume_checkpoint_dir = training.get("resume_checkpoint_dir")
    values = {
        "vla_path": backbone["checkpoint"],
        "data_root_dir": rlds["root"],
        "dataset_name": rlds["dataset_name"],
        "run_root_dir": training["run_root"],
        "use_l1_regression": False,
        "use_diffusion": False,
        "use_flow_matching": objective == FLOW_MATCHING,
        "use_discrete_diffusion": objective == DISCRETE_DIFFUSION,
        "rlds_cpu_threads": training.get("rlds_cpu_threads", 8),
        "num_images_in_input": training.get("num_images_in_input", 3),
        "use_proprio": training.get("use_proprio", True),
        "batch_size": training.get("batch_size", 1),
        "grad_accumulation_steps": training.get("grad_accumulation_steps", 1),
        "allow_batch_geometry_resume": training.get("allow_batch_geometry_resume", False),
        "allow_world_size_resume": training.get("allow_world_size_resume", False),
        "allow_runtime_resume": training.get("allow_runtime_resume", False),
        "attention_implementation": training.get("attention_implementation", "flash_attention_2"),
        "gradient_checkpointing": training.get("gradient_checkpointing", False),
        "learning_rate": training.get("learning_rate", 1e-4),
        "lr_warmup_steps": training.get("lr_warmup_steps", 0),
        "max_steps": training.get("max_steps", 2500),
        "epoch": training.get("epoch"),
        "save_freq": training.get("save_freq", 500),
        "save_latest_checkpoint_only": training.get("save_latest_checkpoint_only", True),
        "save_total_limit": training.get("save_total_limit"),
        "merge_lora_during_training": training.get("merge_lora_during_training", True),
        "shuffle_buffer_size": training.get("shuffle_buffer_size", 100000),
        "image_aug": training.get("image_aug", True),
        "lora_rank": training.get("lora_rank", 32),
        "train_new_action_tokens": training.get("train_new_action_tokens", False),
        "vision_finetune_mode": training.get("vision_finetune_mode", "lora"),
        "vision_learning_rate": training.get("vision_learning_rate"),
        "num_steps_before_decay": training.get("num_steps_before_decay", 100000),
        "wandb_project": training.get("wandb_project", "ssd-vla"),
        "wandb_entity": training.get("wandb_entity", "local"),
        "wandb_log_freq": training.get("wandb_log_freq", 10),
        "log_freq": training.get("log_freq", 10),
        "seed": training.get("seed", 42),
        "run_id_note": training.get("run_id_note"),
        "run_id_override": training.get("run_id_override"),
    }
    if resume:
        values["resume"] = True
        values["resume_step"] = resume_step
        values["resume_checkpoint_dir"] = resume_checkpoint_dir
    if objective == DECIMAL_D3PM:
        values["decimal_d3pm_config"] = config["method_config_path"]
    if objective == BASIS_D3PM:
        values["basis_config"] = config["method_config_path"]
    if objective == SOFT_FEEDBACK:
        values["soft_feedback_config"] = config["method_config_path"]
    if objective == DISCRETE_DIFFUSION:
        values["reweighting"] = method.get("reweighting", "cart")
        values["full_mask_ratio"] = method.get("full_mask_ratio")
    args: list[str] = []
    for key, value in values.items():
        if value is not None:
            args.append(f"--{key}={value}")
    return args


def checkpoint_action_contracts(checkpoint_dir: Path) -> list[dict | str | None]:
    """Return action-contract markers saved with this checkpoint, if any."""
    stats_path = checkpoint_dir / "dataset_statistics.json"
    if not stats_path.is_file():
        return []
    try:
        statistics = json.loads(stats_path.read_text())
    except (OSError, json.JSONDecodeError):
        return []
    return [
        dataset_stats.get("action_contract")
        for dataset_stats in statistics.values()
        if isinstance(dataset_stats, dict) and ("action" in dataset_stats or "action_contract" in dataset_stats)
    ]


def checkpoint_matches_action_contract(checkpoint_dir: Path, expected: dict) -> bool:
    markers = checkpoint_action_contracts(checkpoint_dir)
    return bool(markers) and all(marker == expected for marker in markers)


def find_latest_resumable_checkpoint(
    checkpoint_root: Path,
    expected_action_contract: dict | None = None,
    objective: str = FLOW_MATCHING,
    use_proprio: bool = True,
) -> tuple[Path, int] | None:
    """Find the newest complete checkpoint-N with matching method and action metadata."""
    candidates = []
    step_pattern = re.compile(r"^checkpoint-(\d+)$")
    for path in checkpoint_root.glob("checkpoint-*"):
        match = step_pattern.match(path.name)
        if match:
            candidates.append((int(match.group(1)), path))
    for step, path in sorted(candidates, reverse=True):
        if not training_state_is_complete(path):
            continue
        required = required_checkpoint_files(step, objective, use_proprio)
        if all((path / name).is_file() for name in required) and checkpoint_matches_training_objective(
            path, step, objective
        ):
            if expected_action_contract is not None and not checkpoint_matches_action_contract(
                path, expected_action_contract
            ):
                continue
            return path, step
    return None


def training_state_is_complete(path: Path) -> bool:
    """Legacy weights may resume; a partially written new-format save may not."""
    manifest = path / "training_state.json"
    if not manifest.exists():
        return not (path / "training_state.pt").exists()
    try:
        state = json.loads(manifest.read_text())
        return (
            state["format_version"] == 1
            and state["global_step"] == int(path.name.split("-")[-1])
            and bool(state["files"])
            and all((path / name).is_file() for name in state["files"])
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def main(expected_objective: str | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--learning-rate", type=float, help="override the backbone/auxiliary learning rate")
    parser.add_argument("--vision-learning-rate", type=float, help="override the full visual encoder learning rate")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="override training.batch_size from the experiment YAML (per process/GPU)",
    )
    parser.add_argument(
        "--grad-accumulation",
        type=int,
        default=None,
        help="override training.grad_accumulation_steps from the experiment YAML",
    )
    parser.add_argument(
        "--allow-batch-geometry-resume", action="store_true",
        help="resume with a different microbatch/accumulation pair only if their product is unchanged",
    )
    parser.add_argument(
        "--allow-world-size-resume", action="store_true",
        help="resume with a different GPU count and equal global batch; reset rank RNG and data cursors",
    )
    parser.add_argument(
        "--epoch",
        type=int,
        default=None,
        help="save an extra checkpoint after this dataset epoch and continue to max_steps",
    )
    parser.add_argument(
        "--max_steps",
        "--max-steps",
        dest="max_steps",
        type=int,
        default=None,
        help="override training.max_steps from the experiment YAML",
    )
    parser.add_argument(
        "--save-freq",
        type=int,
        default=None,
        help="override training.save_freq (optimizer steps between checkpoints)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=("override training.run_root; Dream creates the final checkpoint directory below this output root"),
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="short checkpoint directory name under --output (defaults to training.run_id_override)",
    )
    parser.add_argument(
        "--resume-step",
        type=int,
        default=None,
        help="resume training at this completed step; legacy checkpoints restore weights only",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume from the newest checkpoint under --output (base model remains the configured checkpoint)",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--print-launch-output", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--data-threads", type=int, help="tf.data private thread-pool size per training process (default 8)"
    )
    args = parser.parse_args()
    config = load_config(args.config)
    for field in ("learning_rate", "vision_learning_rate"):
        value = getattr(args, field)
        if value is not None:
            config["training"][field] = value
        configured = config["training"].get(field)
        if configured is not None and not 0 < configured < float("inf"):
            parser.error(f"training.{field} must be finite and positive")
    vision_mode = config["training"].get("vision_finetune_mode", "lora")
    vision_lr = config["training"].get("vision_learning_rate")
    if vision_mode not in {"lora", "full"}:
        parser.error("training.vision_finetune_mode must be lora or full")
    if (vision_mode == "full") != (vision_lr is not None):
        parser.error("vision_learning_rate must be set exactly when vision_finetune_mode=full")
    objective = training_objective(config)
    if expected_objective is not None and objective != expected_objective:
        parser.error(f"this launcher requires {expected_objective!r}, but config selects {objective!r}")
    if objective == DECIMAL_D3PM:
        from dream_robotwin.d3pm.runtime import read_method
        read_method(config["method_config_path"])
        if config["training"].get("train_new_action_tokens", False):
            parser.error("Decimal baseline requires frozen native embedding/lm_head")
    if objective == BASIS_D3PM:
        from basis_vla.config import load_method
        config["resolved_basis_method"] = load_method(config["method_config_path"])
        if config["training"].get("train_new_action_tokens", False):
            parser.error("Basis uses existing native tokens; train_new_action_tokens must be false")
    if objective == SOFT_FEEDBACK:
        from dream_robotwin.soft_feedback.config import load_method
        config["resolved_soft_feedback_method"] = load_method(config["method_config_path"])
        if config["training"].get("train_new_action_tokens", False):
            parser.error("Soft feedback requires frozen native embedding/lm_head")
        if config["rlds"]["dataset_name"] != config["resolved_soft_feedback_method"]["dataset_name"]:
            parser.error("Soft feedback dataset differs from the fixed episode manifest")
        source_manifest = Path(config["rlds"]["root"]) / "split_manifest.json"
        from dream_robotwin.soft_feedback.config import digest
        if digest(source_manifest.read_bytes()) != config["resolved_soft_feedback_method"]["split_sha256"]:
            parser.error("Soft feedback RLDS root differs from the checkpoint's fixed episode manifest")
    configured_contract = config["training"].get("action_contract")
    action_metadata, action_space, _, _, _ = action_contract_spec(configured_contract)
    if args.data_threads is not None:
        if args.data_threads < 1:
            parser.error("--data-threads must be positive")
        config["training"]["rlds_cpu_threads"] = args.data_threads
    configured_model_action = config["method_config"].get("action_space")
    if configured_model_action != action_space:
        raise ValueError(f"unsupported experiment model action space: {configured_model_action!r}")
    if args.batch_size is not None:
        if args.batch_size < 1:
            parser.error("--batch-size must be a positive integer")
        config["training"]["batch_size"] = args.batch_size
    if args.grad_accumulation is not None:
        if args.grad_accumulation < 1:
            parser.error("--grad-accumulation must be a positive integer")
        config["training"]["grad_accumulation_steps"] = args.grad_accumulation
    if args.allow_batch_geometry_resume:
        config["training"]["allow_batch_geometry_resume"] = True
    if args.allow_world_size_resume:
        config["training"]["allow_world_size_resume"] = True
    if args.epoch is not None:
        if args.epoch < 1:
            parser.error("--epoch must be a positive integer")
        config["training"]["epoch"] = args.epoch
    if args.max_steps is not None:
        if args.max_steps < 1:
            parser.error("--max_steps must be a positive integer")
        config["training"]["max_steps"] = args.max_steps
    if args.save_freq is not None:
        if args.save_freq < 1:
            parser.error("--save-freq must be a positive integer")
        config["training"]["save_freq"] = args.save_freq
    if args.output is not None:
        output = args.output.expanduser()
        if not output.is_absolute():
            output = (Path.cwd() / output).resolve()
        config["training"]["run_root"] = str(output)
    if args.run_name is not None:
        run_name = args.run_name.strip()
        if not run_name or Path(run_name).name != run_name or run_name in {".", ".."}:
            parser.error("--run-name must be a non-empty single directory name")
        config["training"]["run_id_override"] = run_name
    if args.print_launch_output:
        # Resolve guard logs from the same configuration/overrides as training,
        # before model imports, dataset checks or resume messages.
        print(Path(config["training"]["run_root"]).expanduser().resolve())
        return
    # DREAM_ROBOTWIN_CHECKPOINT is the full/base model path.  A resumable
    # checkpoint only contains LoRA and auxiliary heads, so it must be kept
    # separate from the base model path passed as ``vla_path``.
    checkpoint_override = os.environ.get("DREAM_ROBOTWIN_CHECKPOINT")
    resume_checkpoint_dir = config["training"].get("resume_checkpoint_dir")
    resume_requested = args.resume or args.resume_step is not None or config["training"].get("resume", False)
    if args.resume_step is not None:
        if args.resume_step < 1:
            parser.error("--resume-step must be a positive integer")
        config["training"]["resume"] = True
        config["training"]["resume_step"] = args.resume_step
    elif args.resume:
        config["training"]["resume"] = True

    if resume_requested and args.resume_step is None and config["training"].get("resume_step") is None:
        run_name = config["training"].get("run_id_override")
        if not run_name:
            parser.error("automatic resume requires --run-name or training.run_id_override")
        run_root = Path(config["training"]["run_root"]).expanduser()
        if not run_root.is_absolute():
            run_root = (Path.cwd() / run_root).resolve()
        latest = find_latest_resumable_checkpoint(
            run_root,
            expected_action_contract=action_metadata,
            objective=objective,
            use_proprio=config["training"].get("use_proprio", True),
        )
        if latest is None:
            if objective in {DECIMAL_D3PM, BASIS_D3PM, SOFT_FEEDBACK} and any(run_root.glob("checkpoint-*")):
                parser.error("Existing output has no compatible complete D3PM checkpoint; select a fresh output")
            print(
                f"--resume requested, but no complete checkpoint with action contract {configured_contract!r} "
                f"was found under {run_root}; starting from base model."
            )
            config["training"]["resume"] = False
            config["training"].pop("resume_step", None)
            config["training"].pop("resume_checkpoint_dir", None)
        else:
            resume_checkpoint_dir, resume_step = latest
            config["training"]["resume"] = True
            config["training"]["resume_step"] = resume_step
            config["training"]["resume_checkpoint_dir"] = str(resume_checkpoint_dir)
            print(f"Auto-resuming from checkpoint: {resume_checkpoint_dir} (step={resume_step})")

    if checkpoint_override:
        config["backbone_config"]["checkpoint"] = checkpoint_override
    if config["training"].get("resume"):
        resume_step = config["training"].get("resume_step")
        if not isinstance(resume_step, int) or resume_step < 1:
            parser.error("resume_step must be a positive integer")
        resume_checkpoint_dir = config["training"].get("resume_checkpoint_dir")
        if not resume_checkpoint_dir:
            resume_checkpoint_dir = Path(config["training"]["run_root"]) / f"checkpoint-{resume_step}"
            config["training"]["resume_checkpoint_dir"] = str(resume_checkpoint_dir)
        required = required_checkpoint_files(resume_step, objective, config["training"].get("use_proprio", True))
        missing = [name for name in required if not (Path(resume_checkpoint_dir) / name).is_file()]
        if not training_state_is_complete(Path(resume_checkpoint_dir)):
            parser.error(f"resume checkpoint has incomplete training state: {resume_checkpoint_dir}")
        if missing:
            parser.error(f"resume checkpoint is incomplete: {Path(resume_checkpoint_dir)} missing {', '.join(missing)}")
        if not checkpoint_matches_training_objective(Path(resume_checkpoint_dir), resume_step, objective):
            parser.error(f"resume checkpoint does not match training objective {objective!r}: {resume_checkpoint_dir}")
        if not checkpoint_matches_action_contract(Path(resume_checkpoint_dir), action_metadata):
            found = [
                marker.get("id") if isinstance(marker, dict) else marker
                for marker in checkpoint_action_contracts(Path(resume_checkpoint_dir))
            ]
            parser.error(
                f"resume checkpoint action contract mismatch: expected {configured_contract!r}, "
                f"found {found!r}; start a new run or select a checkpoint trained with the same contract"
            )
        adapter_config = json.loads((Path(resume_checkpoint_dir) / "lora_adapter" / "adapter_config.json").read_text())
        saved_full_vision = "visual" in (adapter_config.get("modules_to_save") or [])
        if saved_full_vision != (vision_mode == "full"):
            parser.error("resume adapter vision_finetune_mode mismatch; choose a separate output and start from base")
        requested_tokens = config["training"].get("train_new_action_tokens", False)
        saved_tokens = adapter_config.get("trainable_token_indices")
        saved_targets = adapter_config.get("target_modules") or []
        if isinstance(saved_targets, str):
            saved_targets = [saved_targets]
        saved_head_lora = any(name.rsplit(".", 1)[-1] == "lm_head" for name in saved_targets)
        if (requested_tokens and (not saved_tokens or not saved_head_lora)) or (
            not requested_tokens and (saved_tokens or saved_head_lora)
        ):
            parser.error(
                f"resume adapter train_new_action_tokens mismatch: requested {requested_tokens}, "
                f"saved token embeddings={bool(saved_tokens)}, lm_head LoRA={saved_head_lora}; "
                "use a separate output directory and start from the base model"
            )
        recorded_base = adapter_config.get("base_model_name_or_path")
        if not checkpoint_override and recorded_base:
            # Never silently resume a Dream-VL adapter onto the YAML's default
            # Dream-VLA backbone. Prefer the base recorded by PEFT at save time.
            recorded_path = Path(recorded_base).expanduser()
            configured_path = Path(config["backbone_config"]["checkpoint"]).expanduser()
            if recorded_path.is_dir():
                config["backbone_config"]["checkpoint"] = str(recorded_path)
            elif configured_path.name != recorded_path.name:
                parser.error(
                    f"saved base model is unavailable: {recorded_base}; set DREAM_ROBOTWIN_CHECKPOINT "
                    "to an existing copy of that same base model"
                )
        elif checkpoint_override and recorded_base:
            if Path(checkpoint_override).name != Path(recorded_base).name:
                parser.error(
                    f"base model mismatch: checkpoint records {recorded_base}, "
                    f"but DREAM_ROBOTWIN_CHECKPOINT={checkpoint_override}"
                )
        print(f"Resume base model: {config['backbone_config']['checkpoint']}", flush=True)
    if objective == DECIMAL_D3PM and config["training"].get("resume"):
        from dream_robotwin.d3pm.runtime import method_identity
        saved = json.loads((Path(config["training"]["resume_checkpoint_dir"]) / "decimal_d3pm.json").read_text())
        if saved["identity"] != method_identity(config["method_config"]):
            parser.error("D3PM checkpoint differs in codec, diffusion schedule or training method")
    if objective == BASIS_D3PM and config["training"].get("resume"):
        from basis_vla.config import method_identity
        saved = json.loads((Path(config["training"]["resume_checkpoint_dir"]) / "basis_vla.json").read_text())
        if saved["identity"] != method_identity(config["resolved_basis_method"]):
            parser.error("Basis checkpoint differs in representation, physical scales or diffusion kernel")
    if objective == SOFT_FEEDBACK and config["training"].get("resume"):
        from dream_robotwin.soft_feedback.config import method_identity
        saved = json.loads((Path(config["training"]["resume_checkpoint_dir"]) / "soft_feedback.json").read_text())
        current_method = config["resolved_soft_feedback_method"]
        current_identity = method_identity(current_method)
        # V5 checkpoints created before the continuous-refinement label was
        # normalized used the human-readable ``half_*`` spelling.  The method
        # and data contract are identical; accept that provenance-only rename
        # so an interrupted run can be resumed without rewriting its weights.
        legacy_method = dict(current_method)
        if legacy_method.get("training_state") == (
                "0.5_all_mask_initialization_0.5_uniform_t_self_trajectory_endpoint"):
            legacy_method["training_state"] = "half_all_mask_initialization_half_uniform_t_self_trajectory_endpoint"
        compatible_identity = method_identity(legacy_method)
        if saved["identity"] not in (current_identity, compatible_identity):
            parser.error("Soft feedback checkpoint differs in loss, feedback, training statistics or split")
    dream_root = Path(config["backbone_config"]["root"])
    checkpoint = Path(config["backbone_config"]["checkpoint"])
    rlds_root = Path(config["rlds"]["root"])
    if not dream_root.is_dir():
        raise FileNotFoundError(f"Dream-VLX root does not exist: {dream_root}")
    from dream_robotwin.data.validation import validate_rlds_sources

    dataset_names = config["rlds"].get("dataset_names")
    if dataset_names is not None and (
        not isinstance(dataset_names, list) or not dataset_names or not all(isinstance(n, str) for n in dataset_names)
    ):
        raise ValueError("rlds.dataset_names must be a non-empty list of strings")
    verified_sources = validate_rlds_sources(rlds_root, dataset_names or [config["rlds"]["dataset_name"]])
    components = comb01_components(rlds_root, config['rlds']['dataset_name'], dataset_names)
    log_startup(f"verified recorded-EEF source schema for {verified_sources} task datasets")
    if args.dry_run:
        print(f"Dream-VLX official trainer (base={checkpoint.name}):")
        print(" ".join(["python", str(dream_root / "vla-scripts" / "finetune_dream.py"), *official_args(config)]))
        print(f"output_root={config['training']['run_root']}")
        print(f"action_contract={configured_contract}")
        print(f"model_action={configured_model_action}")
        print(f"training_objective={objective}")
        run_name = config["training"].get("run_id_override") or "<Dream-generated-run-id>"
        print(f"run_id={run_name} (logging only)")
        print(f"final_checkpoint={config['training']['run_root']}/checkpoint-{config['training']['max_steps']}")
        if config["training"].get("epoch") is not None:
            print(f"epoch_checkpoint_pattern={config['training']['run_root']}/checkpoint-<step>")
        final_checkpoint = Path(config["training"]["run_root"]) / f"checkpoint-{config['training']['max_steps']}"
        print(f"backbone_checkpoint_exists={checkpoint.exists()} rlds_exists={rlds_root.exists()}")
        print(f"final_output_checkpoint_exists={final_checkpoint.exists()}")
        print(f"resume={config['training'].get('resume', False)} resume_step={config['training'].get('resume_step')}")
        return
    if not checkpoint.exists():
        raise FileNotFoundError(f"Dream-VLX checkpoint does not exist: {checkpoint}")
    if not rlds_root.exists():
        raise FileNotFoundError(
            f"RLDS dataset does not exist: {rlds_root}; see "
            "`current_experiments.md` for recorded-EEF dataset preparation"
        )

    if objective == DECIMAL_D3PM:
        from dream_robotwin.d3pm.diffusion import GaussianD3PM
        for bins in {config["method_config"]["motion_bins"], config["method_config"]["gripper_bins"]}:
            GaussianD3PM.from_config(config["method_config"], bins)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    # Dream selects NUM_ACTIONS_CHUNK/ACTION_DIM by inspecting argv at import
    # time; set the final official argv before importing its registry.
    official_argv = [str(dream_root / "vla-scripts" / "finetune_dream.py"), *official_args(config)]
    sys.argv = official_argv
    from dream_robotwin.data.libero_action import ACTION_CONTRACT_ID as LIBERO_ACTION_CONTRACT
    if configured_contract == LIBERO_ACTION_CONTRACT:
        # The explicit LIBERO adapter retains the 14D/H25 ALOHA tape. The
        # upstream detector otherwise sees "libero" in paths and chooses 7D/H8.
        # Resolve this one cached module before registration, without changing
        # the official source or the trainer's actual arguments.
        sys.path.insert(0, str(dream_root))
        try:
            sys.argv = ["finetune_dream.py", "aloha"]
            importlib.import_module("prismatic.vla.constants")
        finally:
            sys.argv = official_argv
    log_startup(f"registering RLDS dataset {config['rlds']['dataset_name']}")
    register_dataset(dream_root, config["rlds"]["dataset_name"], dataset_names, configured_contract)
    if components:
        register_comb01(rlds_root, config['rlds']['dataset_name'], components)
    if objective == SOFT_FEEDBACK:
        from prismatic.vla.datasets.rlds.oxe.configs import OXE_DATASET_CONFIGS
        # Explicit statistics prevent the backend's default split='all' scan.
        OXE_DATASET_CONFIGS[config["rlds"]["dataset_name"]]["dataset_statistics"] = (
            config["resolved_soft_feedback_method"]["statistics_path"]
        )
    from prismatic.vla.constants import ACTION_DIM, ACTION_PROPRIO_NORMALIZATION_TYPE, NUM_ACTIONS_CHUNK

    if (ACTION_DIM, NUM_ACTIONS_CHUNK, ACTION_PROPRIO_NORMALIZATION_TYPE.value) != (14, 25, "bounds"):
        raise ValueError("Dream constants must be 14D, H=25, BOUNDS for this RoboTwin contract")
    log_startup(
        "dispatching Dream trainer; dependency import and model construction may be silent until "
        "the next trainer message"
    )
    runpy.run_path(official_argv[0], run_name="__main__")


if __name__ == "__main__":
    main(expected_objective=SOFT_FEEDBACK)
