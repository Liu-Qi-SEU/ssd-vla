"""Dream processor/trainer/evaluator adapter; reuse multimodal action-embedding injection."""
import json
import sys
from pathlib import Path

import torch
from PIL import Image

from dream_robotwin.prompts import build_action_messages

from .config import (MARKER, MASK_PROTOCOLS, FIXED_PROTOCOL, STRUCTURAL_FIXED_PROTOCOL, V5_PROTOCOL,
                     REFINEMENT_PROTOCOL, CONTINUOUS_REFINEMENT_PROTOCOL,
                     TWO_FORWARD_FULLMASK_PROTOCOL, TWO_FORWARD_EXPERT_PROTOCOL, DENOISING_PROTOCOL,
                     V7_REFINEMENT_PROTOCOL, V7_DENOISING_PROTOCOL,
                     V7_TWO_FORWARD_FULLMASK_PROTOCOL, V7_TWO_FORWARD_EXPERT_PROTOCOL, SOFT_SIMPLEX_PROTOCOL,
                     GRAPH_BRIDGE_PROTOCOL,
                     REFINEMENT_PROTOCOLS,
                     digest, method_identity,
                     validate_fixed_noise, validate_refinement)
from .method import iterate, training_calls
from .representation import ActionRepresentation
from .tokens import CONVENTIONS, SEMANTIC_CONVENTIONS, NativeTape, NoiseConditionedTape, SimplexNoiseTape


class SoftFeedbackTokenizer:
    is_soft_feedback = True

    def __init__(self, tokenizer, config, *, conventions=CONVENTIONS):
        self.tokenizer, self.config = tokenizer, config
        self.is_cot = bool(config.get('cot', {}).get('enabled', False))
        self.representation = ActionRepresentation(
            **config["radii"],
            translation_still_threshold_m=config["translation_still_threshold_m"],
            rotation_still_threshold_rad=config["rotation_still_threshold_rad"],
            action_contract_id=config.get('action_contract', {}).get('id'),
        )
        if config.get('protocol') in MASK_PROTOCOLS:
            if config.get('protocol') not in (V5_PROTOCOL, *REFINEMENT_PROTOCOLS):
                conventions = conventions.replace('All fields remain revisable.',
                    'Masked fields are denoised progressively; revealed fields provide context.')
                conventions = conventions.replace('Decode the final full distributions without selecting a final token.',
                    'Decode each field distribution when it is revealed; token selection only schedules revealing.')
        tape_class = (SimplexNoiseTape if config.get('protocol') in (SOFT_SIMPLEX_PROTOCOL, GRAPH_BRIDGE_PROTOCOL) else
                      NoiseConditionedTape if config.get('protocol') in
                      (V7_REFINEMENT_PROTOCOL, V7_DENOISING_PROTOCOL,
                       V7_TWO_FORWARD_FULLMASK_PROTOCOL, V7_TWO_FORWARD_EXPERT_PROTOCOL) else NativeTape)
        if config.get('single_arm_slot') == 'right':
            single_arm_note = ('\nLIBERO has one Panda arm, encoded in the Right arm fields. '
                               'The Left arm fields are unused padding: still 0 still 0 open; '
                               'only the Right arm commands are executed.')
            if not conventions.endswith(single_arm_note):
                conventions += single_arm_note
        if config.get('action_contract', {}).get('id') == 'piper_sdk_fk_per_arm_base_adjacent_xyz_local_rotvec_v1':
            conventions = conventions.replace(
                'World +x=right, -x=left, +y=forward, -y=backward, +z=up, -z=down.',
                "Translation axes use each Piper arm's own fixed SDK base frame; no common-world axis calibration is assumed.")
        if config.get('action_contract', {}).get('id') == 'piper_x_flange_per_arm_base_adjacent_xyz_local_rotvec_v1':
            conventions = conventions.replace(
                'World +x=right, -x=left, +y=forward, -y=backward, +z=up, -z=down.',
                "Translation axes use each Piper X arm's own fixed base frame; no common-world axis calibration is assumed.")
        if config.get('action_contract', {}).get('id') == 'robotwin_aloha_recorded_eef_chunk_start_xyz_rotvec_absolute_gripper':
            chunk_start_note = ('\nEvery row gives an offset from the same measured end-effector pose at the start of this chunk. '
                                'Translations use world axes; rotations use the local axes at chunk start. '
                                'Decode each row independently from that start pose; do not accumulate rows.')
            if not conventions.endswith(chunk_start_note):
                conventions += chunk_start_note
        self.tape = tape_class(tokenizer, self.representation, conventions=conventions)

    def messages(self, instruction, image_count):
        return build_action_messages(instruction, image_count, {
            "action_prompt": self.tape.conventions.format(
                **self.config["radii"],
                translation_still_threshold_m=self.config["translation_still_threshold_m"],
                rotation_still_threshold_rad=self.config["rotation_still_threshold_rad"],
            )
        })

    def metadata(self):
        version = {"official_soft_mask_v1": 3, "structural_soft_mask_v4": 4,
                   FIXED_PROTOCOL: 5, STRUCTURAL_FIXED_PROTOCOL: 6, V5_PROTOCOL: 7,
                   REFINEMENT_PROTOCOL: 8, CONTINUOUS_REFINEMENT_PROTOCOL: 9,
                   DENOISING_PROTOCOL: 10, V7_REFINEMENT_PROTOCOL: 11, V7_DENOISING_PROTOCOL: 12,
                   TWO_FORWARD_FULLMASK_PROTOCOL: 13, TWO_FORWARD_EXPERT_PROTOCOL: 14,
                   V7_TWO_FORWARD_FULLMASK_PROTOCOL: 15, V7_TWO_FORWARD_EXPERT_PROTOCOL: 16,
                   SOFT_SIMPLEX_PROTOCOL: 17, GRAPH_BRIDGE_PROTOCOL: 18}.get(
                       self.config.get("protocol"), 2)
        return dict(format_version=version,
                    identity=method_identity(self.config), method=self.config,
                    codec=self.tape.metadata())


class SoftFeedbackBatchTransform:
    def __init__(self, action_tokenizer, processor, use_wrist_image=True, use_proprio=True):
        self.codec, self.processor = action_tokenizer, processor
        if not use_wrist_image or not use_proprio:
            raise ValueError("The fixed experiment requires three RGB views and current 14D proprio")

    def __call__(self, batch):
        observation = batch["observation"]
        keys = self.codec.config.get("image_observation_keys",
                                     ("image_primary", "image_left_wrist", "image_right_wrist"))
        images = [Image.fromarray(observation[key][0][::-1] if self.codec.config.get('image_flip_vertical')
                                  else observation[key][0]) for key in keys]
        instruction = batch["task"]["language_instruction"].decode()
        cot_text = None
        if self.codec.is_cot:
            delimiter = self.codec.config['cot']['dataset_delimiter']
            if instruction.count(delimiter) != 1:
                raise ValueError('CoT dataset row must contain exactly one private target delimiter')
            instruction, cot_text = instruction.split(delimiter)
            if not instruction.strip() or not cot_text.strip():
                raise ValueError('CoT training instruction and target must both be non-empty')
        text = self.processor.apply_chat_template(self.codec.messages(instruction, len(images)), tokenize=False,
                                                 add_generation_prompt=True)
        inputs = self.processor(text=[text], images=images, padding=True, return_tensors="pt")
        prefix_ids = inputs["input_ids"][0].tolist()
        fields = {}
        if cot_text is not None:
            cot_config = self.codec.config['cot']
            target = self.codec.tokenizer.encode(cot_text.strip(), add_special_tokens=False)
            eos = self.codec.tokenizer.eos_token_id
            if eos is None:
                raise ValueError('Dream-VL tokenizer must provide EOS for the CoT block')
            target = target + [eos]
            block_size = int(cot_config['block_size'])
            if len(target) > block_size:
                raise ValueError(f'CoT target has {len(target)} tokens, exceeding {block_size}')
            if self.codec.tokenizer.pad_token_id is None:
                raise ValueError('CoT block requires the tokenizer PAD token')
            header = self.codec.tokenizer.encode(cot_config['block_header'], add_special_tokens=False)
            prefix_ids += header
            cot_start = len(prefix_ids)
            cot_ids = target + [self.codec.tokenizer.pad_token_id] * (block_size - len(target))
            ids, positions = self.codec.tape.append(prefix_ids + cot_ids)
            cot_mask = torch.zeros_like(ids, dtype=torch.bool)
            cot_mask[cot_start:cot_start + len(target)] = True
            cot_block_attention = torch.zeros_like(ids, dtype=torch.bool)
            cot_block_attention[cot_start:cot_start + block_size] = True
            block_ids = torch.full_like(ids, 2)
            block_ids[:cot_start] = 0
            block_ids[cot_start:cot_start + len(target)] = 1
            block_ids[cot_start + len(target):cot_start + block_size] = -1
            predictor_positions = torch.arange(cot_start - 1, cot_start + block_size - 1)
            fields = dict(cot_target_mask=cot_mask, cot_block_attention_mask=cot_block_attention,
                          cot_predictor_positions=predictor_positions, block_ids=block_ids)
        else:
            ids, positions = self.codec.tape.append(prefix_ids)
        labels = torch.full_like(ids, -100)
        labels[positions] = ids[positions]  # Layout marker only; never passed as an LM CE target.
        return dict(input_ids=ids, labels=labels, action_positions=positions, **fields,
                    pixel_values=inputs["pixel_values"], image_grid_thw=inputs["image_grid_thw"],
                    proprio=observation["proprio"], dataset_name=batch["dataset_name"], actions=batch["action"])


class SoftFeedbackCollator:
    def __init__(self, *args, **kwargs):
        from prismatic.util.data_utils import PaddedCollatorForActionPrediction
        self.base = PaddedCollatorForActionPrediction(*args, **kwargs)

    def __call__(self, instances):
        if any(len(item["input_ids"]) > self.base.model_max_length for item in instances):
            raise ValueError("Soft feedback tape exceeds context; action truncation is forbidden")
        batch = self.base(instances)
        batch["action_positions"] = torch.stack([item["action_positions"] for item in instances])
        batch["proprio"] = batch["proprio"].reshape(len(instances), 14)
        if 'cot_target_mask' in instances[0]:
            length = batch['input_ids'].shape[1]
            for name, fill, dtype in (('cot_target_mask', False, torch.bool),
                                      ('cot_block_attention_mask', False, torch.bool),
                                      ('block_ids', -1, torch.long)):
                result = torch.full((len(instances), length), fill, dtype=dtype)
                for row, item in enumerate(instances):
                    result[row, :len(item[name])] = item[name]
                batch[name] = result
            batch['attention_mask'][batch['cot_block_attention_mask']] = 1
            batch['cot_predictor_positions'] = torch.stack(
                [item['cot_predictor_positions'] for item in instances])
        return batch


def physical_actions(normalized, config):
    bounds = config["action_bounds"]
    low, high = (normalized.new_tensor(bounds[key]) for key in ("min", "max"))
    mask = torch.tensor(bounds["mask"], device=normalized.device, dtype=torch.bool)
    return torch.where(mask, (normalized + 1) * .5 * (high - low) + low, normalized)


def input_embedding(model):
    return (model.module if hasattr(model, "module") else model).get_input_embeddings()


def policy_dtype(device):
    if device.type != 'cuda':
        return torch.float32
    return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16


def predict_logits(model, codec, batch, features, device, proprio_projector=None):
    ids = batch["input_ids"].to(device)
    positions = batch["action_positions"].to(device)
    action_mask = torch.zeros_like(ids, dtype=torch.bool).scatter_(1, positions, True)
    if not torch.all(ids[action_mask] == codec.tape.mask_id):
        raise ValueError("Future physical tokens must start MASKed; expert inputs are forbidden")
    if codec.config.get('protocol') in (V7_REFINEMENT_PROTOCOL, V7_DENOISING_PROTOCOL,
                                        V7_TWO_FORWARD_FULLMASK_PROTOCOL,
                                        V7_TWO_FORWARD_EXPERT_PROTOCOL, SOFT_SIMPLEX_PROTOCOL):
        from dream_robotwin.soft_mask.v7 import noise_time_features
        if features is None or 'v7_noise_time' not in batch:
            raise ValueError('V7 requires explicit noise time on every forward')
        time_positions = positions[:, :1] - codec.tape.noise_offset
        if not torch.all(ids.gather(1, time_positions) == codec.tape.mask_id):
            raise ValueError('V7 time slot must be the MASK layout carrier')
        action_mask = action_mask.scatter(1, time_positions, True)
        time_embedding = noise_time_features(codec, input_embedding(model), batch['v7_noise_time'],
                                            batch_size=ids.shape[0], device=device)
        features = torch.cat((time_embedding.to(features.dtype), features), dim=1)
    proprio = batch["proprio"].to(device=device, dtype=torch.float32).reshape(ids.shape[0], 14)
    with torch.autocast(device_type=device.type, dtype=policy_dtype(device), enabled=device.type == "cuda"):
        # Passing inputs_embeds here would bypass Dream's image injection.
        output = model(input_ids=ids, attention_mask=batch["attention_mask"].to(device),
                       pixel_values=batch["pixel_values"].to(device=device, dtype=next(model.parameters()).dtype),
                       image_grid_thw=batch["image_grid_thw"].to(device), proprio=proprio,
                       proprio_projector=proprio_projector, all_actions_mask=action_mask,
                       noisy_action_features=features, logits_positions=positions - 1,
                       logits_token_ids=codec.tape.union.to(device),
                       block_ids=batch.get('block_ids', None).to(device) if 'block_ids' in batch else None,
                       use_cache=False, return_dict=True)
    return codec.tape.field_logits(output.logits)


def run_forward(model, codec, batch, device, proprio_projector=None):
    device = torch.device(f"cuda:{device}" if isinstance(device, int) else device)
    if codec.is_cot:
        from dream_robotwin.soft_mask.cot import run_cot_action_forward
        return run_cot_action_forward(model, codec, batch, device, proprio_projector)
    if codec.config.get("protocol") in MASK_PROTOCOLS:
        from dream_robotwin.soft_mask.runtime import run_forward as official_forward
        return official_forward(model, codec, batch, device, proprio_projector)
    actions = physical_actions(batch["actions"].to(device=device, dtype=torch.float32), codec.config)
    training = model.training and torch.is_grad_enabled()
    calls = training_calls(codec.config, device) if training else (1 if codec.config["feedback"] == "direct" else 4)
    logits = iterate(lambda features: predict_logits(model, codec, batch, features, device, proprio_projector),
                     input_embedding(model), codec.tape, codec.config, calls, training=training)
    loss, metrics = codec.representation.loss(
        logits, actions, locality_weight=codec.config["locality_weight"],
        action_loss_weight=codec.config.get("action_loss_weight", 1.0),
        check_bounds=training)
    metrics["model_calls"] = calls
    return loss, metrics


@torch.no_grad()
def sample_actions(model, codec, inputs, proprio, proprio_projector, calls=4, trace=None,
                   allow_refinement_call_override=False):
    if codec.config.get("protocol") in MASK_PROTOCOLS:
        from dream_robotwin.soft_mask.sampling import sample_actions as official_sample
        return official_sample(model, codec, inputs, proprio, proprio_projector, calls=calls, trace=trace,
                               allow_refinement_call_override=allow_refinement_call_override)
    if inputs["input_ids"].shape[0] != 1:
        raise ValueError("Online sampling expects one observation")
    device = inputs["input_ids"].device
    ids, positions = codec.tape.append(inputs["input_ids"][0].tolist())
    if len(ids) > codec.tokenizer.model_max_length:
        raise ValueError("Inference tape exceeds Dream context")
    batch = dict(inputs, input_ids=ids[None].to(device), action_positions=positions[None],
                 attention_mask=torch.ones_like(ids)[None].to(device), proprio=proprio)
    logits = iterate(lambda features: predict_logits(model, codec, batch, features, device, proprio_projector),
                     input_embedding(model), codec.tape, codec.config, calls, trace=trace)
    return codec.representation.decode(logits.softmax(-1))[0].cpu().numpy()


def create_training_codec(tokenizer, config, *, checkpoint=None):
    """New runs use current conventions; resumed runs retain the recorded prompt."""
    conventions = CONVENTIONS
    if checkpoint is not None:
        conventions = load_codec(tokenizer, checkpoint).tape.conventions
    return SoftFeedbackTokenizer(tokenizer, config, conventions=conventions)


def save_metadata(config, tokenizer, directory, *, backbone=None, training=None, official_trainer=None, codec=None):
    if codec is None and official_trainer is not None:
        codec = official_trainer.model.codec
    if codec is None:
        codec = SoftFeedbackTokenizer(tokenizer, config)
    metadata = codec.metadata()
    if metadata["identity"] != method_identity(config):
        raise ValueError("Checkpoint metadata must match the active training codec")
    for key, filename, hash_key in (("statistics_path", "train_statistics.json", "statistics_sha256"),
                                    ("manifest_path", "split_manifest.json", "split_sha256")):
        payload = Path(config[key]).read_bytes()
        if digest(payload) != config[hash_key]:
            raise ValueError(f"Experiment provenance changed during training: {key}")
        (Path(directory) / filename).write_bytes(payload)
    backend = sys.modules.get("dreamvla.modeling_dreamvl")
    if backend is not None:
        location = Path(backend.__file__)
        trainer = location.parent.parent / "vla-scripts/finetune_dream.py"
        metadata["backend"] = dict(model_file=str(location), model_sha256=digest(location.read_bytes()),
                                   trainer_sha256=digest(trainer.read_bytes()))
    if backbone is not None:
        location = Path(backbone)
        metadata["backbone"] = dict(path=str(location), config_sha256=digest((location / "config.json").read_bytes()))
    if training is not None:
        metadata["training"] = training
    if config.get('protocol') in REFINEMENT_PROTOCOLS:
        options = dict(config['refinement'], full_mask_ratio=config['full_mask_ratio'])
        (Path(directory) / 'refinement_config.json').write_text(json.dumps(options, indent=2) + '\n')
    # Refinement and no-mask protocols carry their own metadata and do not
    # have the official transparency head/state used by legacy Soft-Mask.
    if config.get("protocol") in MASK_PROTOCOLS and config.get("protocol") not in REFINEMENT_PROTOCOLS:
        if official_trainer is None:
            raise ValueError("Official Soft-Masking checkpoints must include the trained transparency state")
        from dream_robotwin.soft_mask.runtime import save_state
        save_state(official_trainer, directory)
    (Path(directory) / MARKER).write_text(json.dumps(metadata, indent=2) + "\n")


def load_codec(tokenizer, checkpoint, *, backbone=None):
    saved = json.loads((Path(checkpoint) / MARKER).read_text())
    if saved.get("format_version") not in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18) or method_identity(saved["method"]) != saved["identity"]:
        raise ValueError("Inconsistent soft-feedback checkpoint identity")
    validate_fixed_noise(saved["method"])
    validate_refinement(saved['method'])
    if saved["format_version"] == 1:
        from .legacy import V1SoftFeedbackTokenizer
        codec = V1SoftFeedbackTokenizer(tokenizer, saved["method"])
    else:
        codec = SoftFeedbackTokenizer(tokenizer, saved["method"])
        if codec.tape.metadata() != saved["codec"]:
            shortened = SoftFeedbackTokenizer(tokenizer, saved["method"], conventions=SEMANTIC_CONVENTIONS)
            # Accept only the exact ablation template, not arbitrary prompt edits.
            if shortened.tape.metadata() == saved["codec"]:
                codec = shortened
    if saved['format_version'] in (8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18):
        expected_protocol = {8: REFINEMENT_PROTOCOL, 9: CONTINUOUS_REFINEMENT_PROTOCOL,
                             10: DENOISING_PROTOCOL, 11: V7_REFINEMENT_PROTOCOL,
                             12: V7_DENOISING_PROTOCOL, 13: TWO_FORWARD_FULLMASK_PROTOCOL,
                             14: TWO_FORWARD_EXPERT_PROTOCOL, 15: V7_TWO_FORWARD_FULLMASK_PROTOCOL,
                             16: V7_TWO_FORWARD_EXPERT_PROTOCOL, 17: SOFT_SIMPLEX_PROTOCOL,
                             18: GRAPH_BRIDGE_PROTOCOL}[saved['format_version']]
        if codec.config.get('protocol') != expected_protocol:
            raise ValueError('Checkpoint version does not match its refinement protocol')
        actual = json.loads((Path(checkpoint) / 'refinement_config.json').read_text())
        expected = dict(codec.config['refinement'], full_mask_ratio=codec.config['full_mask_ratio'])
        if actual != expected:
            raise ValueError('Checkpoint refinement path differs from its training method')
    if saved["format_version"] in (3, 4, 5, 6, 7):
        expected = {3: "official_soft_mask_v1", 4: "structural_soft_mask_v4",
                    5: FIXED_PROTOCOL, 6: STRUCTURAL_FIXED_PROTOCOL, 7: V5_PROTOCOL}[saved["format_version"]]
        if codec.config.get("protocol") != expected:
            raise ValueError("Checkpoint version does not match its Soft-Masking protocol")
        state = Path(checkpoint) / "transparency_config.json"
        if not state.is_file():
            raise ValueError("Missing official transparency configuration")
        codec.transparency_config = json.loads(state.read_text())
        codec.transparency_checkpoint = Path(checkpoint)
        if codec.config["feedback"] == "soft_mask" and not (Path(checkpoint) / "transparency_head.pt").is_file():
            raise ValueError("Missing trained transparency head")
    if codec.tape.metadata() != saved["codec"]:
        raise ValueError("Native tokens, prompt or logit alignment differ from checkpoint")
    if backbone is not None and "backbone" in saved:
        if digest((Path(backbone) / "config.json").read_bytes()) != saved["backbone"]["config_sha256"]:
            raise ValueError("Base-model configuration differs from the training backbone")
    for filename, hash_key in (("train_statistics.json", "statistics_sha256"), ("split_manifest.json", "split_sha256")):
        if digest((Path(checkpoint) / filename).read_bytes()) != codec.config[hash_key]:
            raise ValueError(f"Checkpoint provenance mismatch: {filename}")
    return codec
