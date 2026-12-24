"""Mask-free graph heat diffusion and plug-in Bayes bridge for soft action fields."""

import math

import torch

from dream_robotwin.soft_feedback.representation import FIELD_SIZES
from .simplex_diffusion import _features, _validate, soft_action_loss


def heat_kernel(field, time, *, device, dtype):
    if not 0 <= time <= 1:
        raise ValueError('Graph diffusion time must be in [0,1]')
    size = FIELD_SIZES[field]
    weights = torch.zeros(size, size, device=device, dtype=torch.float64)
    if size == 7:
        vectors = torch.tensor([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0],
                                [0, 0, 1], [0, 0, -1], [0, 0, 0]],
                               device=device, dtype=torch.float64)
        distances = torch.cdist(vectors, vectors).square()
        weights = torch.exp(-distances / 2)
        weights.fill_diagonal_(0)
    elif size == 10:
        idx = torch.arange(size - 1, device=device)
        weights[idx, idx + 1] = weights[idx + 1, idx] = 1
    elif size == 2:
        weights[0, 1] = weights[1, 0] = 1
    else:
        raise ValueError('Unknown action field')
    laplacian = torch.diag(weights.sum(-1)) - weights
    gap = torch.linalg.eigvalsh(laplacian)[1]
    kernel = torch.matrix_exp(-8 * float(time) / gap * laplacian)
    return kernel.to(dtype=dtype)


def diffuse(clean, time):
    _validate(clean)
    result = torch.zeros_like(clean)
    for field, size in enumerate(FIELD_SIZES):
        kernel = heat_kernel(field, time, device=clean.device, dtype=clean.dtype)
        result[:, field::5, :size] = clean[:, field::5, :size] @ kernel
    return result


def prior(batch_size, *, device, dtype=torch.float32):
    if batch_size <= 0:
        raise ValueError('Expected positive batch size')
    state = torch.zeros(batch_size, 250, 10, device=device, dtype=dtype)
    for field, size in enumerate(FIELD_SIZES):
        state[:, field::5, :size] = 1 / size
    return state


def reverse_bridge(current, clean, *, time, next_time):
    _validate(current)
    _validate(clean)
    if current.shape != clean.shape or not 0 <= next_time < time <= 1:
        raise ValueError('Expected matching fields and 0 <= next_time < time <= 1')
    result = torch.zeros_like(current)
    for field, size in enumerate(FIELD_SIZES):
        q = clean[:, field::5, :size]
        u_s = q @ heat_kernel(field, next_time, device=q.device, dtype=q.dtype)
        transition = heat_kernel(field, time - next_time, device=q.device, dtype=q.dtype)
        u_t = u_s @ transition
        bridge = (transition.T[None, None, :, :] * u_s[:, :, None, :]) / u_t[:, :, :, None]
        result[:, field::5, :size] = (current[:, field::5, :size].unsqueeze(-2) @ bridge).squeeze(-2)
    return result.clamp_min_(0)


def run_forward(model, codec, batch, device, proprio_projector=None, *, noise_t=None):
    from dream_robotwin.soft_feedback.runtime import physical_actions
    from .loss import clean_probabilities
    from .runtime import create_trainer

    trainer = getattr(codec, '_official_trainer', None)
    if trainer is None:
        trainer = create_trainer(model, codec, proprio_projector,
                                 vision_learning_rate=1e-5 if codec.config.get('training_vision_mode') == 'full' else None)
    adapter = trainer.model
    adapter.set_batch(batch)
    actions = physical_actions(batch['actions'].to(device=device, dtype=torch.float32), codec.config)
    clean, _ = clean_probabilities(codec.representation, actions,
                                  check_bounds=model.training and torch.is_grad_enabled())
    if noise_t is None:
        level = torch.zeros(1, device=adapter.device, dtype=torch.long)
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            level.random_(0, 11)
        if torch.distributed.is_initialized():
            torch.distributed.broadcast(level, src=0)
        noise_t = int(level.item()) / 10
    if not math.isfinite(noise_t) or not 0 <= noise_t <= 1:
        raise ValueError('Graph diffusion training time must be in [0,1]')
    with torch.no_grad():
        state = diffuse(clean.detach(), noise_t)
    adapter.batch = dict(adapter.batch, v7_noise_time=float(noise_t))
    ids = torch.full((actions.shape[0], 251), adapter.compact_mask_id, device=adapter.device, dtype=torch.long)
    ids[:, 0] = 0  # Layout carriers; every action embedding comes from the soft state.
    output = adapter(input_ids=ids, inputs_embeds=_features(adapter, state))
    loss, metrics = soft_action_loss(codec.representation, output.field_logits, actions, clean,
                                     action_weight=codec.config.get('action_loss_weight', 1.0))
    if adapter.calls != 1:
        raise RuntimeError('GraphBridge training requires one model call')
    metrics.update(model_calls=1, noise_t=float(noise_t))
    return loss, metrics


@torch.no_grad()
def sample_actions(adapter, calls, *, trace=None):
    if not 1 <= calls <= 250 or adapter.batch['input_ids'].shape[0] != 1:
        raise ValueError('Expected one observation and 1..250 calls')
    state = prior(1, device=adapter.device)
    ids = torch.full((1, 251), adapter.compact_mask_id, device=adapter.device, dtype=torch.long)
    ids[:, 0] = 0
    for step in range(calls):
        time, next_time = (calls - step) / calls, (calls - step - 1) / calls
        adapter.batch = dict(adapter.batch, v7_noise_time=time)
        output = adapter(input_ids=ids, inputs_embeds=_features(adapter, state))
        clean = output.field_logits.float().softmax(-1)
        if trace is not None:
            trace.append(clean.detach().cpu())
        state = reverse_bridge(state, clean, time=time, next_time=next_time)
    return adapter.codec.representation.decode(state)[0].cpu().numpy()
