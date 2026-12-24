"""No-graph Dirichlet path for soft action fields (250 slots, valid sizes 2/7/10)."""

import math

import torch
import torch.nn.functional as F

from dream_robotwin.soft_feedback.representation import FIELD_SIZES


def _validate(probabilities):
    if probabilities.ndim != 3 or probabilities.shape[1:] != (250, 10):
        raise ValueError('Expected padded probabilities [batch, 250, 10]')
    if not torch.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError('Expected finite nonnegative probabilities')
    for field, size in enumerate(FIELD_SIZES):
        values = probabilities[:, field::5]
        if not torch.allclose(values[..., :size].sum(-1), torch.ones_like(values[..., 0]), atol=2e-5):
            raise ValueError('Valid candidates must sum to one')
        if (values[..., size:] != 0).any():
            raise ValueError('Invalid padded candidates must have zero probability')


def _sample_dirichlet(concentration):
    # A zero concentration describes a legitimate face of the simplex. Torch's
    # Dirichlet rejects it, so sample Gamma only on the nonzero support.
    positive = concentration > 0
    gammas = torch._standard_gamma(concentration.clamp_min(torch.finfo(concentration.dtype).tiny))
    gammas = gammas * positive
    total = gammas.sum(-1, keepdim=True)
    if (total <= 0).any():
        raise FloatingPointError('Dirichlet sample underflowed; adjust concentration/time grid')
    return gammas / total


def prior(batch_size, *, epsilon, device, dtype=torch.float32):
    if not math.isfinite(epsilon) or epsilon <= 0 or batch_size <= 0:
        raise ValueError('Expected positive finite epsilon and batch_size')
    state = torch.zeros((batch_size, 250, 10), device=device, dtype=dtype)
    for field, size in enumerate(FIELD_SIZES):
        concentration = torch.full((batch_size, 50, size), epsilon / size, device=device, dtype=dtype)
        state[:, field::5, :size] = _sample_dirichlet(concentration)
    return state


def forward_sample(clean, *, time, epsilon):
    """P_t | Q ~ Dir(epsilon * ((1-t)/t * Q + uniform_prior))."""
    _validate(clean)
    if not math.isfinite(time) or not 0 <= time <= 1 or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('Expected time in [0,1] and positive finite epsilon')
    if time == 0:
        return clean.clone()
    state = torch.zeros_like(clean)
    for field, size in enumerate(FIELD_SIZES):
        alpha = epsilon * ((1 - time) / time * clean[:, field::5, :size] + 1 / size)
        state[:, field::5, :size] = _sample_dirichlet(alpha)
    return state


def reverse_bridge(current, clean, *, time, next_time, epsilon):
    """Known-clean bridge; clean=model output is a plug-in approximation at inference."""
    _validate(current)
    _validate(clean)
    if (current.shape != clean.shape or not math.isfinite(time) or not math.isfinite(next_time)
            or not 0 <= next_time < time <= 1 or not math.isfinite(epsilon) or epsilon <= 0):
        raise ValueError('Expected matching fields, 0 <= next_time < time <= 1, and epsilon > 0')
    if next_time == 0:
        return clean.clone()
    c_time = epsilon / time
    increment = epsilon * (1 / next_time - 1 / time)
    weight = torch.distributions.Beta(c_time, increment).sample(current.shape[:-1]).to(
        device=current.device, dtype=current.dtype)
    result = torch.zeros_like(current)
    for field, size in enumerate(FIELD_SIZES):
        innovation = _sample_dirichlet(increment * clean[:, field::5, :size])
        result[:, field::5, :size] = (
            weight[:, field::5, None] * current[:, field::5, :size]
            + (1 - weight[:, field::5, None]) * innovation)
    return result


def _features(adapter, state):
    compact = adapter.compact_probabilities(state)
    action = compact.to(adapter.embedding.weight.dtype) @ adapter.embedding.weight
    dummy = adapter.embedding.weight[0].expand(action.shape[0], 1, -1)
    return torch.cat((dummy, action), dim=1)


def soft_action_loss(representation, logits, actions, clean, *, action_weight=1.0):
    """All-five-field canonical soft CE plus the original normalized action MSE."""
    _validate(clean)
    ce = []
    probabilities = logits.float().softmax(-1)
    for field, size in enumerate(FIELD_SIZES):
        labels = clean[:, field::5, :size]
        scores = logits[:, field::5, :size].float()
        ce.append(-(labels * F.log_softmax(scores, dim=-1)).sum(-1).mean())
    soft_ce = torch.stack(ce).mean()
    decoded = representation.decode(probabilities)
    targets = representation.canonicalize_actions(actions)
    scales = probabilities.new_tensor(
        ([representation.translation_radius] * 3 + [representation.rotation_radius] * 3 + [1.]) * 2)
    action_mse = ((decoded - targets) / scales).square().mean()
    loss = soft_ce + action_weight * action_mse
    return loss, {'soft_ce': float(soft_ce.detach()), 'action_mse': float(action_mse.detach()),
                  'loss_value': float(loss.detach())}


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
    epsilon = codec.config['refinement']['epsilon']
    if noise_t is None:
        level = torch.zeros(1, device=adapter.device, dtype=torch.long)
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            level.random_(1, 11)
        if torch.distributed.is_initialized():
            torch.distributed.broadcast(level, src=0)
        noise_t = int(level.item()) / 10
    if not math.isfinite(noise_t) or not 0 < noise_t <= 1:
        raise ValueError('Soft simplex training time must be in (0,1]')
    with torch.no_grad():
        state = forward_sample(clean.detach(), time=noise_t, epsilon=epsilon)
    adapter.batch = dict(adapter.batch, v7_noise_time=float(noise_t))
    ids = torch.full((actions.shape[0], 251), adapter.compact_mask_id,
                     device=adapter.device, dtype=torch.long)
    ids[:, 0] = 0
    output = adapter(input_ids=ids, inputs_embeds=_features(adapter, state))
    loss, metrics = soft_action_loss(codec.representation, output.field_logits, actions, clean,
                                     action_weight=codec.config.get('action_loss_weight', 1.0))
    if adapter.calls != 1:
        raise RuntimeError('Soft simplex training requires one model call')
    metrics.update(model_calls=1, noise_t=float(noise_t), prior_concentration=epsilon)
    return loss, metrics


@torch.no_grad()
def sample_actions(adapter, calls, *, trace=None):
    if not 1 <= calls <= 250:
        raise ValueError('Expected 1..250 model calls')
    batch_size = adapter.batch['input_ids'].shape[0]
    if batch_size != 1:
        raise ValueError('Simplex sampler expects one observation')
    epsilon = adapter.codec.config['refinement']['epsilon']
    state = prior(batch_size, epsilon=epsilon, device=adapter.device)
    ids = torch.full((batch_size, 251), adapter.compact_mask_id,
                     device=adapter.device, dtype=torch.long)
    ids[:, 0] = 0
    for step in range(calls):
        time = (calls - step) / calls
        adapter.batch = dict(adapter.batch, v7_noise_time=time)
        output = adapter(input_ids=ids, inputs_embeds=_features(adapter, state))
        clean = output.field_logits.float().softmax(-1)
        if trace is not None:
            trace.append(clean.detach().cpu())
        state = reverse_bridge(state, clean, time=time, next_time=(calls - step - 1) / calls,
                               epsilon=epsilon)
    return adapter.codec.representation.decode(state)[0].cpu().numpy()
