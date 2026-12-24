"""Dream-VLA Flow Matching / Discrete Diffusion adapter for RoboTwin XPolicyLab.

Training keeps the 7B base model separate from LoRA and the three trained
Flow-Matching components.  This adapter reconstructs that layout at startup,
then exposes XPolicyLab's ``update_obs``/``get_action`` interface.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from PIL import Image

from dream_robotwin.data.action_contract import (
    ACTION_CONTRACT_ID,
    ACTION_CONTRACT_METADATA,
    ACTION_HORIZON,
    decode_relative_eef_actions,
)
from dream_robotwin.data.pose import eef_state_to_robotwin_action, eef_state_vector_from_observation
from dream_robotwin.data import chunk_start_action
from dream_robotwin.data.validation import validate_action_statistics
from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import unpack_robot_state


def _state_vector(obs: dict[str, Any]) -> np.ndarray:
    return eef_state_vector_from_observation(obs)


def _as_rgb(value: Any) -> np.ndarray:
    image = np.asarray(value)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"expected HxWx3 RGB image, got shape={image.shape}")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def _image(vision: dict[str, Any], *names: str) -> Image.Image:
    for name in names:
        entry = vision.get(name)
        if entry is not None:
            if isinstance(entry, dict):
                entry = entry.get("color", entry.get("rgb"))
            if entry is not None:
                return Image.fromarray(_as_rgb(entry)).convert("RGB")
    raise KeyError(f"none of the camera keys are present: {names}")


class Model(ModelTemplate):
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = dict(cfg)
        self.action_chunk = int(cfg.get("action_chunk", ACTION_HORIZON))
        if self.action_chunk != ACTION_HORIZON:
            raise ValueError(
                f"checkpoint action horizon is {ACTION_HORIZON}, but evaluation requested {self.action_chunk}"
            )
        self.execution_horizon = int(cfg.get("execution_horizon", 16))
        if not 1 <= self.execution_horizon <= self.action_chunk:
            raise ValueError(
                f"execution_horizon must be between 1 and {self.action_chunk}, got {self.execution_horizon}"
            )
        self.checkpoint = Path(cfg.get("checkpoint_path", cfg.get("checkpoint", ""))).expanduser()
        configured_contract = cfg.get("action_contract", ACTION_CONTRACT_ID)
        if configured_contract not in (ACTION_CONTRACT_ID, chunk_start_action.ACTION_CONTRACT_ID):
            raise ValueError(f"unsupported evaluation action_contract: {configured_contract!r}")
        self.action_contract_metadata = (chunk_start_action.ACTION_CONTRACT_METADATA
            if configured_contract == chunk_start_action.ACTION_CONTRACT_ID else ACTION_CONTRACT_METADATA)
        self.decode_actions = (chunk_start_action.decode_chunk_start_eef_actions
            if configured_contract == chunk_start_action.ACTION_CONTRACT_ID else decode_relative_eef_actions)
        self.base_model_path = Path(cfg.get("base_model_path", os.getenv("DREAM_VL_CHECKPOINT", "data/Dream-VL-7B"))).expanduser()
        self.dream_root = Path(
            cfg.get(
                "dream_root",
                os.environ.get("DREAM_ROBOTWIN_BACKEND_ROOT", str(Path(os.getenv("DREAM_VLX_ROOT", "Dream-VLX")) / "vla")),
            )
        ).expanduser()
        if not self.checkpoint.is_dir():
            raise FileNotFoundError(f"Dream-RoboTwin checkpoint does not exist: {self.checkpoint}")
        self.action_method = str(cfg.get("action_method", "soft_feedback"))
        if self.action_method != "soft_feedback":
            raise ValueError(f"unsupported Dream action method: {self.action_method}")
        if (self.checkpoint / "tweedie_config.json").exists():
            raise ValueError("Checkpoint is not a supported Dream FM/DD model")
        self.use_decimal_d3pm = self.action_method == "decimal_d3pm"
        self.use_basis = self.action_method == "basis_d3pm"
        self.use_soft_feedback = self.action_method == "soft_feedback"
        if (self.checkpoint / "soft_feedback.json").exists() != self.use_soft_feedback:
            raise ValueError("Checkpoint soft-feedback marker and requested action_method disagree")
        basis_marker = self.checkpoint / "basis_vla.json"
        if basis_marker.exists() != self.use_basis:
            raise ValueError("Checkpoint Basis marker and requested action_method disagree")
        marker = self.checkpoint / "decimal_d3pm.json"
        if marker.exists() != self.use_decimal_d3pm:
            raise ValueError("Checkpoint decimal-D3PM marker and requested action_method disagree")
        self.use_discrete_diffusion = self.action_method in (
            "discrete_diffusion", "decimal_d3pm", "basis_d3pm", "soft_feedback"
        )
        if self.use_discrete_diffusion and (
            list(self.checkpoint.glob("action_head--*_checkpoint.pt"))
            or list(self.checkpoint.glob("noisy_action_projector--*_checkpoint.pt"))
        ):
            raise ValueError("Discrete Diffusion requires a token-only checkpoint, not a continuous action head")
        if not self.base_model_path.is_dir():
            raise FileNotFoundError(
                f"Dream-VLA base model does not exist: {self.base_model_path}; "
                "populate the cache with commands.sh before starting evaluation"
            )

        self.unnorm_key = str(cfg.get("unnorm_key", "native_robotwin_adjust_bottle_aloha"))
        norm_stats = json.loads((self.checkpoint / "dataset_statistics.json").read_text())
        dataset_stats = norm_stats.get(self.unnorm_key, {})
        action_contract = dataset_stats.get("action_contract")
        if action_contract != self.action_contract_metadata:
            found_contract = action_contract.get("id") if isinstance(action_contract, dict) else action_contract
            raise ValueError(
                f"checkpoint action contract must be {configured_contract!r}, found {found_contract!r}; "
                "checkpoints trained with a different action definition must be retrained before evaluation"
            )

        # Dream selects the ALOHA action constants at import time by inspecting argv.
        validate_action_statistics(dataset_stats)
        if "aloha" not in " ".join(sys.argv).lower():
            sys.argv.append("--aloha")
        sys.path.insert(0, str(self.dream_root))
        from dreamvla.configuration_dreamvl import DreamVLAConfig
        from dreamvla.modeling_dreamvl import DreamVLAForActionPrediction
        from experiments.robot.openvla_utils import (
            get_action_head,
            get_noisy_action_projector,
            get_processor,
            get_proprio_projector,
            normalize_proprio,
            prepare_images_for_vla,
        )
        from peft import PeftModel
        from prismatic.vla.constants import ACTION_DIM, ACTION_PROPRIO_NORMALIZATION_TYPE, NUM_ACTIONS_CHUNK

        if (ACTION_DIM, NUM_ACTIONS_CHUNK, ACTION_PROPRIO_NORMALIZATION_TYPE.value) != (14, 25, "bounds"):
            raise ValueError("Dream constants must be 14D, H=25, BOUNDS for this RoboTwin contract")

        requested_device = str(cfg.get("device", "cuda:0"))
        self.device = torch.device(requested_device if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        attention = str(cfg.get("attention_implementation", "sdpa"))
        vla_cfg = DreamVLAConfig.from_pretrained(
            self.base_model_path, n_action_bins=256, norm_stats={}, local_files_only=True
        )
        vla_cfg.vision_config._attn_implementation = attention
        vla_cfg._attn_implementation = attention
        base = DreamVLAForActionPrediction.from_pretrained(
            self.base_model_path,
            config=vla_cfg,
            torch_dtype=self.dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            local_files_only=True,
            attn_implementation=attention,
        )
        lora_path = self.checkpoint / "lora_adapter"
        adapter_config = json.loads((lora_path / "adapter_config.json").read_text())
        if "visual" in (adapter_config.get("modules_to_save") or []):
            # Match training FP32 visual weights before PEFT loads them;
            # the forward path still uses BF16 autocast on CUDA.
            base.visual.float()
        self.model = PeftModel.from_pretrained(base, lora_path, local_files_only=True)
        # predict_action is a method on the wrapped Dream model, so make the
        # statistics available on that underlying model as well as the PEFT wrapper.
        base.norm_stats = norm_stats
        base.config.norm_stats = norm_stats
        self.model.norm_stats = norm_stats
        self.model.to(self.device).eval()
        if self.unnorm_key not in self.model.norm_stats:
            raise KeyError(f"dataset statistics key is missing: {self.unnorm_key}")

        helper_cfg = SimpleNamespace(
            pretrained_checkpoint=str(self.checkpoint),
            use_l1_regression=False,
            use_diffusion=False,
            use_flow_matching=self.action_method == "flow_matching",
            num_diffusion_steps_train=50,
            num_diffusion_steps_inference=50,
            center_crop=True,
            num_images_in_input=3,
            use_proprio=True,
            unnorm_key=self.unnorm_key,
        )
        self._prepare_images = prepare_images_for_vla
        self._normalize_proprio = normalize_proprio
        self.processor = get_processor(helper_cfg)
        self.soft_feedback_codec = None
        if self.use_soft_feedback:
            from dream_robotwin.soft_feedback.runtime import load_codec
            self.soft_feedback_codec = load_codec(self.processor.tokenizer, self.checkpoint, backbone=self.base_model_path)
            if self.unnorm_key != self.soft_feedback_codec.config["dataset_name"]:
                raise ValueError("Soft feedback requires the checkpoint's training-only dataset statistics key")
            if self.soft_feedback_codec.config["action_bounds"] != norm_stats[self.unnorm_key]["action"]:
                raise ValueError("Checkpoint normalization differs from soft-feedback physical scales")
        self.basis_codec = None
        if self.use_basis:
            from basis_vla.config import method_identity as basis_identity
            from dream_robotwin.basis.runtime import BasisActionTokenizer
            metadata = json.loads(basis_marker.read_text())
            if basis_identity(metadata["method"]) != metadata["identity"]:
                raise ValueError("Basis checkpoint method metadata is inconsistent")
            self.basis_codec = BasisActionTokenizer(self.processor.tokenizer, metadata["method"])
            if self.basis_codec.method.tape.metadata() != metadata["codec"]:
                raise ValueError("Basis tokenizer differs from its training checkpoint")
        self.decimal_codec = None
        if self.use_decimal_d3pm:
            from dream_robotwin.d3pm.runtime import DecimalActionTokenizer, validate_method, method_identity
            metadata = json.loads(marker.read_text())
            method = validate_method(dict(metadata["method"]))
            if method_identity(method) != metadata["identity"]:
                raise ValueError("D3PM checkpoint method metadata is inconsistent")
            if cfg.get("d3pm_matrix_cache"):
                method["matrix_cache"] = cfg["d3pm_matrix_cache"]
            self.decimal_codec = DecimalActionTokenizer(self.processor.tokenizer, method)
            if self.decimal_codec.metadata() != metadata["codec"]:
                raise ValueError("Base tokenizer or numeric codec differs from D3PM checkpoint")
            for bins, _ in self.decimal_codec.groups(torch.device("cpu")):
                self.decimal_codec.diffusion(bins)
        hidden = base.config.hidden_size
        # Dream's discrete branch uses the language-model token head directly.
        # Its checkpoint has no continuous action head or noisy-action projector.
        self.action_head = None
        self.noisy_action_projector = None
        if not self.use_discrete_diffusion:
            self.action_head = get_action_head(helper_cfg, hidden).to(self.device).eval()
            self.noisy_action_projector = get_noisy_action_projector(helper_cfg, hidden).to(self.device).eval()
        self.proprio_projector = get_proprio_projector(helper_cfg, hidden, proprio_dim=14).to(
            device=self.device, dtype=self.dtype
        ).eval()

        self.flow_steps = int(cfg.get("flow_steps", cfg.get("steps", 1)))
        self.sampling_steps = self.flow_steps
        if self.use_discrete_diffusion:
            self.sampling_steps = int(cfg.get("discrete_steps", 4))
        if self.use_decimal_d3pm:
            self.sampling_steps = int(cfg.get("d3pm_steps", self.decimal_codec.config["inference_steps"]))
            if not 1 <= self.sampling_steps <= self.decimal_codec.config["diffusion_steps"]:
                raise ValueError("D3PM inference steps outside trained diffusion horizon")
            # Precompute exact respaced transitions during startup, not the first robot action.
            grid = np.rint(np.linspace(self.decimal_codec.config["diffusion_steps"], 0,
                                      self.sampling_steps + 1)).astype(int)
            for bins, _ in self.decimal_codec.groups(torch.device("cpu")):
                for stop, start in zip(grid[:-1], grid[1:]):
                    if start:
                        self.decimal_codec.diffusion(bins).interval_matrix(int(start), int(stop))
        if self.use_basis:
            self.sampling_steps = self.basis_codec.config["inference_steps"]
            if int(cfg.get("basis_steps", self.sampling_steps)) != self.sampling_steps:
                raise ValueError("Basis readout noise level is trained for the checkpoint's inference step count")
        if self.use_soft_feedback:
            from dream_robotwin.soft_feedback.config import (REFINEMENT_PROTOCOLS, DENOISING_PROTOCOL,
                                                             V7_DENOISING_PROTOCOL)

            official_softmask = self.soft_feedback_codec.config.get("protocol") in (
                "official_soft_mask_v1", "official_soft_mask_v3_fixed", "official_soft_mask_v5")
            refinement = self.soft_feedback_codec.config.get("protocol") in REFINEMENT_PROTOCOLS
            is_direct = self.soft_feedback_codec.config["feedback"] == "direct"
            default_calls = (self.soft_feedback_codec.config["refinement"]["calls"]
                             if refinement else 1 if is_direct else 4)
            self.sampling_steps = int(cfg.get("feedback_calls", default_calls))
            self.allow_refinement_call_override = bool(cfg.get("allow_refinement_call_override", False))
            if refinement:
                if self.soft_feedback_codec.config.get('protocol') in (DENOISING_PROTOCOL, V7_DENOISING_PROTOCOL):
                    if not 1 <= self.sampling_steps <= 250:
                        raise ValueError('V6 supports 1..250 refinement calls, independent of training')
                elif cfg.get("allow_refinement_call_override", False):
                    if not 1 <= self.sampling_steps <= 250:
                        raise ValueError("V5 refinement diagnostic override supports 1..250 calls")
                elif self.sampling_steps != default_calls:
                    raise ValueError(f"V5 refinement requires feedback_calls={default_calls} from its checkpoint")
            elif official_softmask:
                if not 1 <= self.sampling_steps <= 250:
                    raise ValueError("Official action diffusion supports 1..250 native denoising steps")
            elif self.soft_feedback_codec.config.get("protocol") in (
                    "structural_soft_mask_v4", "structural_soft_mask_v4_fixed"):
                if not 1 <= self.sampling_steps <= 50:
                    raise ValueError("Structural action diffusion supports 1..50 arm-group denoising steps")
            elif not 1 <= self.sampling_steps <= 8 or (is_direct and self.sampling_steps != 1):
                raise ValueError("D requires feedback_calls=1; H/S allow 1..8, with >4 diagnostic only")
        if self.sampling_steps < 1:
            raise ValueError("sampling steps must be positive")
        self.instruction = str(cfg.get("instruction", "adjust the bottle"))
        self.last_obs: dict[str, Any] | None = None
        self.previous_obs: dict[str, Any] | None = None
        self.batch_obs: list[dict[str, Any]] = []
        self.action_log = Path(cfg["action_log"]).expanduser() if cfg.get("action_log") else None
        if self.action_log:
            self.action_log.parent.mkdir(parents=True, exist_ok=True)
        stage_reasoning = cfg.get("stage_reasoning", False)
        self.stage_reasoning_enabled = (
            stage_reasoning if isinstance(stage_reasoning, bool)
            else str(stage_reasoning).strip().lower() in {"1", "true", "yes", "on"}
        )
        self.stage_reasoning_max_new_tokens = int(cfg.get("stage_reasoning_max_new_tokens", 96))
        if not 16 <= self.stage_reasoning_max_new_tokens <= 256:
            raise ValueError("stage_reasoning_max_new_tokens must be between 16 and 256")
        self.stage_reasoning_steps = int(cfg.get("stage_reasoning_steps", 32))
        if not 1 <= self.stage_reasoning_steps <= 128:
            raise ValueError("stage_reasoning_steps must be between 1 and 128")
        if self.stage_reasoning_enabled:
            from dream_robotwin.soft_feedback.config import CONTINUOUS_REFINEMENT_PROTOCOL
            if not self.use_soft_feedback or self.soft_feedback_codec.config.get("protocol") != CONTINUOUS_REFINEMENT_PROTOCOL:
                raise ValueError("Stage reasoning pilot is only enabled for the continuous-refinement V5 checkpoint")
        self.stage_reasoning_calls = 0
        d3pm_trace = cfg.get("d3pm_trace") or os.environ.get("DREAM_ROBOTWIN_D3PM_TRACE")
        self.d3pm_trace = Path(d3pm_trace).expanduser() if d3pm_trace else None
        self.d3pm_trace_source = str(cfg.get("d3pm_trace_source", "unspecified"))
        self._d3pm_trace_written = False
        self.case_meta: dict[str, Any] = {}
        print(
            f"[DreamRoboTwin] loaded checkpoint={self.checkpoint} "
            f"base={self.base_model_path} device={self.device} attention={attention} "
            f"objective={self.action_method} steps={self.sampling_steps} "
            f"prediction_horizon={self.action_chunk} execution_horizon={self.execution_horizon} "
            f"stage_reasoning={self.stage_reasoning_enabled}",
            flush=True,
        )

    def prepare_case(self, case_meta: dict[str, Any] | None = None) -> None:
        self.case_meta = dict(case_meta or {})
        self.previous_obs = None
        if case_meta and case_meta.get("instruction"):
            self.instruction = str(case_meta["instruction"])

    def update_obs(self, obs: dict[str, Any]) -> None:
        if self.last_obs is not None:
            self.previous_obs = self.last_obs
        self.last_obs = obs
        if obs.get("instruction"):
            self.instruction = str(obs["instruction"])

    def update_obs_batch(self, obs_list: list[dict[str, Any]]) -> None:
        self.batch_obs = list(obs_list)

    def eval_capabilities(self) -> dict[str, Any]:
        """Explicit contract for the optional simulator throughput adapter."""
        return {
            "schema": 1,
            "policy": "DreamRoboTwin",
            "observation_history_required": bool(self.stage_reasoning_enabled),
            "action_format": "complete_absolute_bimanual_ee",
        }

    def get_action(self) -> list[dict[str, np.ndarray]]:
        if self.last_obs is None:
            raise RuntimeError("get_action called before update_obs")
        vision = self.last_obs.get("vision", {}) or {}
        images = [
            np.asarray(_image(vision, "cam_head", "cam_high")),
            np.asarray(_image(vision, "cam_left_wrist")),
            np.asarray(_image(vision, "cam_right_wrist")),
        ]
        images = self._prepare_images(images, SimpleNamespace(center_crop=True))
        prompt = f"What action should the robot take to {self.instruction}?"
        conversation = [
            {
                "role": "user",
                "content": [{"type": "image"}] * len(images)
                + [{"type": "text", "text": prompt}],
            }
        ]
        if getattr(self, "use_soft_feedback", False):
            conversation = self.soft_feedback_codec.messages(self.instruction, len(images))
        elif getattr(self, "use_basis", False):
            conversation = self.basis_codec.messages(self.instruction, len(images))
        elif getattr(self, "use_decimal_d3pm", False):
            from dream_robotwin.prompts import build_action_messages
            conversation = build_action_messages(self.instruction, len(images), self.decimal_codec.config)
        chunk_start_state = _state_vector(self.last_obs)
        stage_summary = None
        stage_record = None
        if self.stage_reasoning_enabled:
            previous_images = None
            previous_state = None
            if self.previous_obs is not None:
                previous_vision = self.previous_obs.get("vision", {}) or {}
                previous_images = [
                    np.asarray(_image(previous_vision, "cam_head", "cam_high")),
                    np.asarray(_image(previous_vision, "cam_left_wrist")),
                    np.asarray(_image(previous_vision, "cam_right_wrist")),
                ]
                previous_images = self._prepare_images(previous_images, SimpleNamespace(center_crop=True))
                previous_state = _state_vector(self.previous_obs).tolist()
            stage_summary, stage_record = self._infer_task_progress(
                previous_images, images, previous_state, chunk_start_state.tolist()
            )
            from dream_robotwin.soft_feedback.stage_reasoning import add_stage_hypothesis
            conversation = add_stage_hypothesis(conversation, stage_summary)
        text = self.processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=images, padding=True, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items() if isinstance(value, torch.Tensor)}
        pixel_values = inputs.pop("pixel_values").to(dtype=self.dtype)
        stats = self.model.norm_stats[self.unnorm_key]["proprio"]
        proprio = torch.as_tensor(
            self._normalize_proprio(chunk_start_state, stats),
            dtype=self.dtype,
            device=self.device,
        ).unsqueeze(0)
        generation_args = {}
        if self.use_discrete_diffusion:
            # Same generation interface/default algorithm as Dream's evaluator.
            generation_args = dict(
                top_p=None,
                top_k=None,
                temperature=0.0,
                eps=1e-3,
                alg="maskgit_plus",
                alg_temp=0.0,
                eos_penalty=0.0,
            )
        if getattr(self, "use_soft_feedback", False):
            from dream_robotwin.soft_feedback.runtime import sample_actions as sample_soft_feedback_actions
            model_actions = sample_soft_feedback_actions(
                self.model, self.soft_feedback_codec, dict(inputs, pixel_values=pixel_values),
                proprio, self.proprio_projector, calls=self.sampling_steps,
                allow_refinement_call_override=self.allow_refinement_call_override,
            )
        elif getattr(self, "use_basis", False):
            from dream_robotwin.basis.runtime import sample_actions as sample_basis_actions
            model_actions = sample_basis_actions(self.model, self.basis_codec, dict(inputs, pixel_values=pixel_values),
                                                  proprio, self.proprio_projector)
        elif getattr(self, "use_decimal_d3pm", False):
            from dream_robotwin.d3pm.runtime import sample_actions
            trace = None
            if self.d3pm_trace and not self._d3pm_trace_written:
                trace = {
                    "trace_source": self.d3pm_trace_source,
                    "case_meta": self.case_meta,
                    "checkpoint": str(self.checkpoint),
                    "action_method": self.action_method,
                    "sampling_steps": self.sampling_steps,
                    "prediction_horizon": self.action_chunk,
                    "execution_horizon": self.execution_horizon,
                    "unnorm_key": self.unnorm_key,
                    "instruction": self.instruction,
                    "prompt_text": text,
                    "input_token_count": int(inputs["input_ids"].shape[-1]),
                    "image_shapes": [list(np.asarray(image).shape) for image in images],
                    "chunk_start_eef_state": chunk_start_state.tolist(),
                    "normalized_proprio": proprio.detach().float().cpu().numpy().reshape(-1).tolist(),
                    "action_contract": self.action_contract_metadata["id"],
                }
            model_actions = sample_actions(
                self.model, self.decimal_codec, dict(inputs, pixel_values=pixel_values),
                proprio, self.proprio_projector, self.model.norm_stats[self.unnorm_key]["action"],
                self.sampling_steps, trace=trace,
            )
        else:
            model_actions = self.model.predict_action(
                **inputs,
                pixel_values=pixel_values,
                unnorm_key=self.unnorm_key,
                action_chunk=self.action_chunk,
                action_head=self.action_head,
                noisy_action_projector=self.noisy_action_projector,
                vocab_size=len(self.processor.tokenizer),
                proprio=proprio,
                proprio_projector=self.proprio_projector,
                use_flow_matching=self.action_method == "flow_matching",
                use_discrete_diffusion=self.use_discrete_diffusion,
                steps=self.sampling_steps,
                **generation_args,
            )
        model_actions = np.asarray(model_actions, dtype=np.float32).reshape(self.action_chunk, 14)
        actions = self.decode_actions(model_actions, chunk_start_state)
        actions[:, [6, 13]] = np.clip(actions[:, [6, 13]], 0.0, 1.0)
        # XPolicyLab executes the returned list before requesting a fresh
        # observation-conditioned prediction. Discard the unused suffix;
        # never queue it across inference calls or alter the trained horizon.
        executable_actions = actions[: self.execution_horizon]
        if getattr(self, "use_decimal_d3pm", False) and self.d3pm_trace and not self._d3pm_trace_written:
            trace["absolute_eef_target_chunk"] = actions.tolist()
            trace["returned_eef_target_chunk"] = executable_actions.tolist()
            self.d3pm_trace.parent.mkdir(parents=True, exist_ok=True)
            image_dir = self.d3pm_trace.parent / (self.d3pm_trace.stem + "_images")
            image_dir.mkdir(parents=True, exist_ok=True)
            trace["processed_observation_images"] = []
            for name, image in zip(("head", "left_wrist", "right_wrist"), images):
                image_path = image_dir / f"{name}.png"
                Image.fromarray(np.asarray(image).astype(np.uint8)).save(image_path)
                trace["processed_observation_images"].append(str(image_path))
            self.d3pm_trace.write_text(json.dumps(trace, indent=2) + "\n", encoding="utf-8")
            self._d3pm_trace_written = True
        if self.action_log:
            with self.action_log.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "checkpoint": str(self.checkpoint),
                            "action_method": self.action_method,
                            "sampling_steps": self.sampling_steps,
                            "prediction_horizon": self.action_chunk,
                            "execution_horizon": self.execution_horizon,
                            "action_contract": self.action_contract_metadata["id"],
                            "stage_reasoning": stage_record,
                            "chunk_start_eef_state": chunk_start_state.tolist(),
                            "model_action_chunk": model_actions.tolist(),
                            "absolute_eef_target_chunk": actions.tolist(),
                            "returned_eef_target_chunk": executable_actions.tolist(),
                        }
                    )
                    + "\n"
                )
        packed = np.stack([eef_state_to_robotwin_action(action) for action in executable_actions])
        return unpack_robot_state(packed, "ee", {"arm_dim": [7, 7], "ee_dim": [1, 1]}, source_type="obs")

    def _infer_task_progress(self, previous_images, current_images, previous_state, current_state):
        from dream_robotwin.soft_feedback.stage_reasoning import build_stage_messages

        images = (previous_images or []) + current_images
        messages = build_stage_messages(
            self.instruction, previous_images is not None, previous_state, current_state
        )
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[prompt], images=images, padding=True, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items() if isinstance(value, torch.Tensor)}
        input_length = int(inputs["input_ids"].shape[-1])
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype=self.dtype)
        input_ids = inputs.pop("input_ids")
        attention_mask = inputs.pop("attention_mask")

        self.stage_reasoning_calls += 1
        started = time.perf_counter()
        generated = self.model.diffusion_generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=self.stage_reasoning_max_new_tokens,
            return_dict_in_generate=True,
            output_history=False,
            steps=self.stage_reasoning_steps,
            temperature=0.0,
            top_p=None,
            top_k=None,
            alg="maskgit_plus",
            alg_temp=0.0,
            eos_penalty=0.0,
            use_cache=False,
            **inputs,
        )
        summary = self.processor.tokenizer.decode(
            generated.sequences[0, input_length:], skip_special_tokens=True
        ).strip()
        if not summary:
            summary = "No task-progress summary was generated."
        record = {
            "type": "stage_reasoning",
            "call": self.stage_reasoning_calls,
            "time_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "checkpoint": str(self.checkpoint),
            "case_meta": self.case_meta,
            "instruction": self.instruction,
            "previous_observation_available": previous_images is not None,
            "previous_eef_state": previous_state,
            "current_eef_state": current_state,
            "summary": summary,
            "denoising_steps": self.stage_reasoning_steps,
            "max_new_tokens": self.stage_reasoning_max_new_tokens,
            "generation_seconds": round(time.perf_counter() - started, 4),
        }
        line = json.dumps(record, ensure_ascii=False)
        print(f"[stage-reasoning] {line}", flush=True)
        if self.action_log:
            with self.action_log.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        return summary, record

    def get_action_batch(self, env_idx_list: list[int] | None = None) -> list[list[dict[str, np.ndarray]]]:
        if env_idx_list is not None and len(env_idx_list) != len(self.batch_obs):
            raise ValueError("env_idx_list and buffered observations must have the same length")
        chunks = []
        for obs in self.batch_obs:
            self.update_obs(obs)
            chunks.append(self.get_action())
        return chunks

    def reset(self) -> None:
        self.last_obs = None
        self.previous_obs = None
        self.batch_obs = []
