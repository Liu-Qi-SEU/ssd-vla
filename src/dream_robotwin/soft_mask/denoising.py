"""V6: one sampled noise level, direct clean-distribution corruption, one forward.

Noise time is the MASK weight: t=1 is all MASK, t=0 is clean. Magnitude
interpolation defines INPUT embeddings only; the existing numerical loss is
unchanged. Inference uses self-predictions and a separately selected step count.
"""
import math

import torch

from .loss import clean_probabilities
from .v7 import graph_corrupt, heat_time
from dream_robotwin.soft_feedback.config import V7_DENOISING_PROTOCOL


def sample_noise_time(config, device):
    """Sample the configured MASK point mass, otherwise uniform t; zero removes it."""
    sample = torch.ones(1, device=device, dtype=torch.float32)
    distributed = torch.distributed.is_initialized()
    if not distributed or torch.distributed.get_rank() == 0:
        if torch.rand((), device=device) >= config['full_mask_ratio']:
            sample[0] = torch.rand((), device=device)
    if distributed:
        torch.distributed.broadcast(sample, src=0)
    return float(sample.item())


def noisy_features(adapter, actions, noise_t, *, check_bounds=True):
    noise_t = float(noise_t)
    if not math.isfinite(noise_t) or not 0.0 <= noise_t <= 1.0:
        raise ValueError('V6 noise_t must be finite and in [0,1] (1 = all MASK)')
    if adapter.codec.config.get('protocol') == V7_DENOISING_PROTOCOL:
        adapter.batch = dict(adapter.batch, v7_noise_time=noise_t)
    clean, _ = clean_probabilities(adapter.codec.representation, actions, check_bounds=check_bounds)
    if adapter.codec.config.get('protocol') == V7_DENOISING_PROTOCOL:
        clean = graph_corrupt(clean, adapter.codec.representation, noise_t * heat_time(adapter.codec.config))
    compact = adapter.compact_probabilities(clean)
    weight = adapter.embedding.weight
    clean_embedding = compact.to(weight.dtype) @ weight
    action = noise_t * weight[adapter.compact_mask_id] + (1.0 - noise_t) * clean_embedding
    dummy = weight[0].expand(action.shape[0], 1, -1)
    return torch.cat((dummy, action), dim=1)


def run_forward(model, codec, batch, device, proprio_projector=None, *, noise_t=None):
    from dream_robotwin.soft_feedback.runtime import physical_actions
    from .runtime import create_trainer

    trainer = getattr(codec, '_official_trainer', None)
    if trainer is None:
        trainer = create_trainer(model, codec, proprio_projector, learning_rate=1e-4,
                                 vision_learning_rate=1e-5 if codec.config.get('training_vision_mode') == 'full' else None)
    adapter = trainer.model
    adapter.set_batch(batch)  # No visible-expert-field restoration in the bridge.
    actions = physical_actions(batch['actions'].to(device=device, dtype=torch.float32), codec.config)
    training = model.training and torch.is_grad_enabled()
    noise_t = sample_noise_time(codec.config, adapter.device) if noise_t is None else float(noise_t)
    features = noisy_features(adapter, actions, noise_t, check_bounds=training)
    ids = torch.full((actions.shape[0], 251), adapter.compact_mask_id,
                     device=adapter.device, dtype=torch.long)
    ids[:, 0] = 0
    output = adapter(input_ids=ids, inputs_embeds=features)
    loss, metrics = codec.representation.loss(output.field_logits, actions,
        locality_weight=codec.config['locality_weight'],
        action_loss_weight=codec.config.get('action_loss_weight', 1.0),
        check_bounds=training)
    if adapter.calls != 1:
        raise RuntimeError('V6 training must perform exactly one model forward')
    metrics.update(model_calls=adapter.calls, noise_t=noise_t, mask_embedding_weight=noise_t,
                   refinement_t=1.0 - noise_t, initialization_batch=int(noise_t == 1.0),
                   supervised_fraction=1.0, time_weight=1.0,
                   full_mask_ratio=codec.config['full_mask_ratio'])
    if codec.config.get('protocol') == V7_DENOISING_PROTOCOL:
        metrics['graph_tau'] = noise_t * heat_time(codec.config)
    return loss, metrics
