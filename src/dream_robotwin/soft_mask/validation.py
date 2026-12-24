"""Fixed held-out generation/completion checks; no training targets in generation."""
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch

from dream_robotwin.soft_feedback.config import (VALIDATED_PROTOCOLS, REFINEMENT_PROTOCOLS,
                                                STRUCTURAL_FIXED_PROTOCOL, V5_PROTOCOL, DENOISING_PROTOCOL,
                                                V7_REFINEMENT_PROTOCOL, V7_DENOISING_PROTOCOL,
                                                TWO_FORWARD_FULLMASK_PROTOCOL, TWO_FORWARD_EXPERT_PROTOCOL,
                                                V7_TWO_FORWARD_FULLMASK_PROTOCOL, V7_TWO_FORWARD_EXPERT_PROTOCOL)
from dream_robotwin.soft_feedback.evaluation import action_metrics, aggregate, validation_anchors
from dream_robotwin.soft_feedback.runtime import SoftFeedbackBatchTransform, SoftFeedbackCollator, sample_actions
from .loss import clean_probabilities
from .runtime import ActionModelBridge


def field_metrics(codec, probabilities, target, mask=None):
    q, true_magnitude = codec.representation.targets(target.cpu(), check_bounds=False)
    p = probabilities.float().cpu()
    mask = torch.ones(p.shape[:2], dtype=torch.bool) if mask is None else mask.cpu()
    result = {}
    for field, size, slots in codec.representation.groups():
        selected = mask[:, slots]
        if field in (0, 2, 4) and selected.any():
            truth = q[:, slots, :size]
            kl = (truth * (truth.clamp_min(1e-30).log() - p[:, slots, :size].clamp_min(1e-30).log())).sum(-1)
            result[f'field_{field}/masked_kl'] = float(kl[selected].mean())
    predicted = (p.reshape(-1, 25, 2, 5, 10)[..., [1, 3], :] * torch.arange(10) / 9).sum(-1)
    selected = mask.reshape(-1, 25, 2, 5)[..., [1, 3]]
    for i, name in enumerate(('translation', 'rotation')):
        valid = selected[..., i]
        if valid.any():
            result[f'{name}/masked_magnitude_mae'] = float(
                (predicted[..., i] - true_magnitude[..., i]).abs()[valid].mean())
    return result


@torch.no_grad()
def validate_checkpoint(model, processor, codec, projector, statistics, checkpoint, output, frames=None):
    """Use saved SM state, a fixed observation set and independent mask generators.

    Caller restores training RNG/modes and synchronizes distributed ranks. Only
    unwrapped modules belong here, so other ranks can wait without DDP forwards.
    """
    if codec.config.get('protocol') not in VALIDATED_PROTOCOLS:
        raise ValueError('This validation belongs to fixed Soft-Masking protocols only')
    refinement = codec.config.get('protocol') in REFINEMENT_PROTOCOLS
    from experiments.robot.openvla_utils import normalize_proprio

    options = codec.config['validation']
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if frames is None:
        frames = list(validation_anchors(Path(codec.config['manifest_path']).parent, codec,
                                        options['anchors_per_episode']))
    device = next(model.parameters()).device
    transform = SoftFeedbackBatchTransform(codec, processor)
    collator = SoftFeedbackCollator(processor.tokenizer.model_max_length, processor.tokenizer.pad_token_id)
    # A separate codec keeps the training trainer/bridge and its current batch intact.
    validation_codec = type(codec)(codec.tokenizer, codec.config)
    validation_codec.transparency_checkpoint = Path(checkpoint)
    adapter = ActionModelBridge(model, validation_codec, projector)
    records = []
    started = time.perf_counter()
    with (output / 'anchors.jsonl').open('w') as handle:
        for number, (episode, index, raw) in enumerate(frames):
            record_start = len(records)
            frame = copy.deepcopy(raw)
            start = frame['observation']['proprio'][0].copy()
            target = torch.from_numpy(frame['action'])[None]
            frame['observation']['proprio'] = normalize_proprio(start, statistics['proprio'])[None]
            batch = collator([transform(frame)])
            _, suffix = codec.tape.append([])
            prefix = int(batch['action_positions'][0, 0] - suffix[0])
            observation = {key: batch[key].to(device) for key in ('pixel_values', 'image_grid_thw')}
            observation['input_ids'] = batch['input_ids'][:, :prefix].to(device)
            trace = []
            # No ground-truth future actions enter this branch.
            sample_actions(model, validation_codec, observation, batch['proprio'].to(device), projector,
                           calls=options['calls'], trace=trace)
            for step in (range(1, options['calls'] + 1) if refinement else (1, options['calls'])):
                p = trace[step - 1]
                prediction = codec.representation.decode(p)[0].numpy()
                metrics = action_metrics(prediction, target[0].numpy(), start, codec.representation)
                metrics.update(field_metrics(codec, p, target))
                label = 'refinement' if refinement else 'allmask'
                records.append(dict(episode=episode, anchor=index, call=f'{label}_step_{step}', metrics=metrics))
            if refinement:
                for row in records[record_start:]:
                    if not all(np.isfinite(value) for value in row['metrics'].values()):
                        raise RuntimeError('Nonfinite held-out refinement metrics')
                    handle.write(json.dumps(row) + '\n')
                continue
            # Standard random-mask completion: score ONLY hidden fields.
            ids = adapter.set_batch(batch, target.to(device), check_bounds=False)
            mask = torch.rand((1, 250), generator=torch.Generator().manual_seed(options['seed'] + number)) < options['mask_probability']
            noisy = ids.clone()
            noisy[:, 1:] = noisy[:, 1:].masked_fill(mask.to(device), adapter.compact_mask_id)
            mask_full = torch.cat((torch.zeros(1, 1, dtype=torch.bool), mask), 1).to(device)
            p = adapter(input_ids=noisy, mask_idx=mask_full).field_logits.float().softmax(-1).cpu()
            q, _ = clean_probabilities(codec.representation, target, check_bounds=False)
            prediction = codec.representation.decode(torch.where(mask[..., None], p, q))[0].numpy()
            metrics = field_metrics(codec, p, target, mask)
            metrics.update({'completed/' + key: value for key, value in action_metrics(
                prediction, target[0].numpy(), start, codec.representation).items()})
            records.append(dict(episode=episode, anchor=index, call='random_mask50', metrics=metrics))
            adapter.actions = None
            for row in records[-3:]:
                if not all(np.isfinite(value) for value in row['metrics'].values()):
                    raise RuntimeError('Nonfinite held-out validation metrics')
                handle.write(json.dumps(row) + '\n')
    summary = dict(checkpoint=str(checkpoint), options=options, results=aggregate(records),
                   elapsed_seconds=time.perf_counter() - started)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    for condition, result in summary['results'].items():
        mean = result['episode_mean']
        key = 'completed/prefix16/normalized_mse' if condition == 'random_mask50' else 'prefix16/normalized_mse'
        version = ('v7-2f-fullmask' if codec.config['protocol'] == V7_TWO_FORWARD_FULLMASK_PROTOCOL else
                   'v7-2f-expert-init' if codec.config['protocol'] == V7_TWO_FORWARD_EXPERT_PROTOCOL else
                   'v5-2f-fullmask' if codec.config['protocol'] == TWO_FORWARD_FULLMASK_PROTOCOL else
                   'v5-2f-expert-init' if codec.config['protocol'] == TWO_FORWARD_EXPERT_PROTOCOL else
                   'v7-refinement' if codec.config['protocol'] == V7_REFINEMENT_PROTOCOL else
                   'v7-denoising' if codec.config['protocol'] == V7_DENOISING_PROTOCOL else
                   'v6-denoising' if codec.config['protocol'] == DENOISING_PROTOCOL else 'v5-refinement' if refinement else 'v5' if codec.config['protocol'] == V5_PROTOCOL else
                   'v4' if codec.config['protocol'] == STRUCTURAL_FIXED_PROTOCOL else 'v3')
        print(f'[{version}-fixed-validation] {condition} anchors={result["anchors"]} {key}={mean[key]:.6g}', flush=True)
    return frames, summary


def distributed_checkpoint_validation(*, cfg, model, processor, codec, projector, statistics,
                                      checkpoint, output, main_process):
    """All ranks participate; validation cannot alter training RNG or module modes."""
    manifest = json.loads(Path(codec.config['manifest_path']).read_text())
    cotrain_all50 = (manifest.get('task_mode') == 'single_arm_cotrain'
                     and len(manifest['train']) == 300
                     and len(manifest.get('components', [])) == 6
                     and all(len(row['train']) == 50 and not row['val']
                             for row in manifest['components']))
    if (manifest.get('training_protocol') in ('all50_no_holdout_v1', 'libero_goal10_all50_no_holdout_v1',
                                              'task3_held_three_combinations_all150_no_holdout_v1')
            or cotrain_all50) and not manifest['val']:
        if main_process:
            Path(output).mkdir(parents=True, exist_ok=True)
            (Path(output) / 'summary.json').write_text(json.dumps(dict(
                status='skipped_no_offline_holdout', train_episodes=len(manifest['train']),
                validation_episodes=0, checkpoint=str(checkpoint)), indent=2) + '\n')
            print('[all50-validation] no held-out episodes; closed-loop evaluation is separate', flush=True)
        return
    from prismatic.training.checkpointing import capture_rng_state, restore_rng_state
    import torch.distributed as dist

    rng = capture_rng_state()
    model = model.module if hasattr(model, 'module') else model
    projector = projector.module if hasattr(projector, 'module') else projector
    modes = model.training, projector.training
    error = [None]
    try:
        if main_process:
            model.eval()
            projector.eval()
            try:
                frames, _ = validate_checkpoint(model, processor, codec, projector, statistics, checkpoint,
                                                output, getattr(cfg, '_fixed_validation_frames', None))
                cfg._fixed_validation_frames = frames
            except Exception as exc:
                error[0] = f'{type(exc).__name__}: {exc}'
        dist.broadcast_object_list(error, src=0)
        if error[0] is not None:
            raise RuntimeError('Fixed Soft-Masking checkpoint validation failed: ' + error[0])
    finally:
        model.train(modes[0])
        projector.train(modes[1])
        restore_rng_state(rng)
