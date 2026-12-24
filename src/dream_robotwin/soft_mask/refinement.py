"""Train on states from the same self-conditioned trajectory used at inference.

This is the reviewed V5 refinement protocol, not upstream masked-LM training.
Only the sampled prediction receives gradients; all preceding predictions are
detached. Expert future actions are loss targets and never trajectory inputs.
"""
from contextlib import nullcontext

import torch
from dream_robotwin.soft_feedback.config import (
    CONTINUOUS_REFINEMENT_PROTOCOL, TWO_FORWARD_FULLMASK_PROTOCOL, TWO_FORWARD_EXPERT_PROTOCOL,
    DENOISING_PROTOCOL, V7_REFINEMENT_PROTOCOL, V7_DENOISING_PROTOCOL,
    V7_TWO_FORWARD_FULLMASK_PROTOCOL, V7_TWO_FORWARD_EXPERT_PROTOCOL,
)
from .loss import clean_probabilities
from .v7 import graph_corrupt, heat_time


def feedback_lambda(config, step, calls, target_t=None):
    if not 1 <= calls <= 250 or not 0 <= step < calls:
        raise ValueError('Expected a valid refinement step within 1..250 calls')
    if step == 0:
        return 0.0
    if config.get('protocol') in (CONTINUOUS_REFINEMENT_PROTOCOL, TWO_FORWARD_FULLMASK_PROTOCOL,
                                  TWO_FORWARD_EXPERT_PROTOCOL, DENOISING_PROTOCOL,
                                  V7_REFINEMENT_PROTOCOL, V7_DENOISING_PROTOCOL):
        if calls < 2:
            raise ValueError('Continuous refinement needs at least two calls')
        endpoint = 1.0 if target_t is None else float(target_t)
        if not 0.0 <= endpoint <= 1.0:
            raise ValueError('Continuous refinement endpoint t must be in [0,1]')
        return endpoint * step / (calls - 1)
    path = config['refinement']['path']
    if path == 'pure':
        return 1.0
    if path in ('linear_mask_mix', 'physical_graph_mask_to_distribution'):
        return step / (calls - 1)
    raise ValueError(f'Unknown refinement path: {path}')


def state_features(adapter, previous, step, calls, target_t=None):
    """Shared train/inference transition; IDs remain MASK layout carriers."""
    lam = feedback_lambda(adapter.codec.config, step, calls, target_t)
    is_v7 = adapter.codec.config.get('protocol') in (
        V7_REFINEMENT_PROTOCOL, V7_DENOISING_PROTOCOL,
        V7_TWO_FORWARD_FULLMASK_PROTOCOL, V7_TWO_FORWARD_EXPERT_PROTOCOL)
    if is_v7:
        adapter.batch = dict(adapter.batch, v7_noise_time=1.0 - lam)
    mask = adapter.embedding.weight[adapter.compact_mask_id]
    if previous is None:
        if step != 0:
            raise ValueError('Only initialization may omit the previous prediction')
        batch_size = adapter.batch['input_ids'].shape[0]
        action = mask.expand(batch_size, 250, -1)
    else:
        if step == 0:
            raise ValueError('Initialization must use MASK without a prediction')
        probabilities = previous.detach()
        if is_v7:
            probabilities = graph_corrupt(probabilities, adapter.codec.representation,
                                          (1.0 - lam) * heat_time(adapter.codec.config))
        compact = adapter.compact_probabilities(probabilities)
        predicted = compact.to(adapter.embedding.weight.dtype) @ adapter.embedding.weight
        action = (1.0 - lam) * mask + lam * predicted
    dummy = adapter.embedding.weight[0].expand(action.shape[0], 1, -1)
    return torch.cat((dummy, action), dim=1)


def trajectory(adapter, calls, *, target_step=None, target_t=None, trace=None):
    """Run the inference path or a detached prefix plus one supervised endpoint."""
    stop = calls - 1 if target_step is None else target_step
    if not 0 <= stop < calls:
        raise ValueError('Training position must belong to the configured inference path')
    batch_size = adapter.batch['input_ids'].shape[0]
    ids = torch.full((batch_size, 251), adapter.compact_mask_id,
                     dtype=torch.long, device=adapter.device)
    ids[:, 0] = 0
    previous = None
    for step in range(stop + 1):
        # One gradient-bearing forward, with the same state update as inference.
        context = nullcontext() if target_step == step else torch.no_grad()
        with context:
            features = state_features(adapter, previous, step, calls, target_t)
            output = adapter(input_ids=ids, inputs_embeds=features)
            previous = output.field_logits.float().softmax(-1)
        if trace is not None:
            trace.append(previous.detach().cpu())
    return output


def sample_training_state(config, device):
    """Sample optional initialization supervision, otherwise a continuous endpoint.

    full_mask_ratio=0 removes the extra initialization-supervised batches.
    DDP ranks share both the branch and t so they take identical forward paths.
    """
    sample = torch.zeros(2, dtype=torch.float32, device=device)
    distributed = torch.distributed.is_initialized()
    if not distributed or torch.distributed.get_rank() == 0:
        if torch.rand((), device=device) < config['full_mask_ratio']:
            sample[0] = 1.0
        else:
            sample[1] = torch.rand((), device=device)
    if distributed:
        torch.distributed.broadcast(sample, src=0)
    return bool(sample[0].item()), float(sample[1].item())


def sample_uniform_t(device):
    """Sample one noise level and broadcast it so DDP ranks share the path."""
    value = torch.zeros(1, dtype=torch.float32, device=device)
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        value[0] = torch.rand((), device=device)
    if torch.distributed.is_initialized():
        torch.distributed.broadcast(value, src=0)
    return float(value.item())


def _distribution_features(adapter, probabilities, noise_t, *, physical_graph=False):
    """Convert a full field distribution into a MASK-to-distribution input."""
    mask = adapter.embedding.weight[adapter.compact_mask_id]
    probabilities = probabilities.detach()
    if physical_graph:
        probabilities = graph_corrupt(probabilities, adapter.codec.representation,
                                      noise_t * heat_time(adapter.codec.config))
    compact = adapter.compact_probabilities(probabilities)
    predicted = compact.to(adapter.embedding.weight.dtype) @ adapter.embedding.weight
    action = noise_t * mask + (1.0 - noise_t) * predicted
    dummy = adapter.embedding.weight[0].expand(action.shape[0], 1, -1)
    return torch.cat((dummy, action), dim=1)


def _expert_distribution_features(adapter, actions, noise_t, *, check_bounds, physical_graph=False):
    clean, _ = clean_probabilities(adapter.codec.representation, actions, check_bounds=check_bounds)
    return _distribution_features(adapter, clean, noise_t, physical_graph=physical_graph)


def two_forward_trajectory(adapter, *, noise_t, expert_actions=None, trace=None, physical_graph=False):
    """Run a two-pass Refinement path; only the second pass carries grad."""
    batch_size = adapter.batch['input_ids'].shape[0]
    ids = torch.full((batch_size, 251), adapter.compact_mask_id,
                     dtype=torch.long, device=adapter.device)
    ids[:, 0] = 0
    if expert_actions is None:
        mask = adapter.embedding.weight[adapter.compact_mask_id]
        first_features = torch.cat((
            adapter.embedding.weight[0].expand(batch_size, 1, -1),
            mask.expand(batch_size, 250, -1)), dim=1)
    else:
        first_features = _expert_distribution_features(
            adapter, expert_actions, noise_t, check_bounds=adapter.check_bounds,
            physical_graph=physical_graph)
    if physical_graph:
        adapter.batch = dict(adapter.batch, v7_noise_time=(1.0 if expert_actions is None else noise_t))
    with torch.no_grad():
        first = adapter(input_ids=ids, inputs_embeds=first_features)
        first_probabilities = first.field_logits.float().softmax(-1)
    if trace is not None:
        trace.append(first_probabilities.detach().cpu())
    if physical_graph:
        adapter.batch = dict(adapter.batch, v7_noise_time=noise_t)
    second_features = _distribution_features(adapter, first_probabilities, noise_t,
                                             physical_graph=physical_graph)
    second = adapter(input_ids=ids, inputs_embeds=second_features)
    if trace is not None:
        trace.append(second.field_logits.float().softmax(-1).detach().cpu())
    return second


class RefinementTrainer:
    """Keep Dream's outer optimizer/checkpoint loop without MLM corruption."""
    def __init__(self, adapter, learning_rate, vision_learning_rate=None):
        self.model = adapter
        self.learning_rate = float(learning_rate)
        self.vision_learning_rate = vision_learning_rate
        self.optimizer = None

    def create_optimizer(self):
        if self.optimizer is None:
            trainable = [p for p in self.model.parameters() if p.requires_grad]
            groups = [{'params': trainable, 'lr': self.learning_rate, 'name': 'backbone_and_aux'}]
            if self.vision_learning_rate is not None:
                vla = self.model.vla.module if hasattr(self.model.vla, 'module') else self.model.vla
                base = vla.get_base_model() if hasattr(vla, 'get_base_model') else vla
                visual = [p for p in base.visual.parameters() if p.requires_grad]
                if not visual:
                    raise ValueError('Full vision tuning selected but no trainable visual weights found')
                visual_ids = {id(p) for p in visual}
                if not visual_ids.issubset({id(p) for p in trainable}):
                    raise ValueError('Full visual parameters are not registered as trainable')
                groups = [
                    {'params': [p for p in trainable if id(p) not in visual_ids],
                     'lr': self.learning_rate, 'name': 'backbone_and_aux'},
                    {'params': visual, 'lr': float(self.vision_learning_rate), 'name': 'vision'},
                ]
            self.optimizer = torch.optim.AdamW(groups, weight_decay=0.0)
        return self.optimizer


def run_forward(model, codec, batch, device, proprio_projector=None, *, target_step=None, target_t=None):
    if codec.config.get('protocol') in (DENOISING_PROTOCOL, V7_DENOISING_PROTOCOL):
        if target_step is not None or target_t is not None:
            raise ValueError('V6 samples a noise level, not a self-refinement trajectory endpoint')
        from .denoising import run_forward as denoising_forward
        return denoising_forward(model, codec, batch, device, proprio_projector)
    from dream_robotwin.soft_feedback.runtime import physical_actions
    from .runtime import create_trainer

    trainer = getattr(codec, '_official_trainer', None)
    if trainer is None:
        trainer = create_trainer(model, codec, proprio_projector,
                                 learning_rate=1e-4,
                                 vision_learning_rate=1e-5 if codec.config.get('training_vision_mode') == 'full' else None)
    adapter = trainer.model
    actions = physical_actions(batch['actions'].to(device=device, dtype=torch.float32), codec.config)
    adapter.set_batch(batch)
    two_forward_protocols = (TWO_FORWARD_FULLMASK_PROTOCOL, TWO_FORWARD_EXPERT_PROTOCOL,
                             V7_TWO_FORWARD_FULLMASK_PROTOCOL, V7_TWO_FORWARD_EXPERT_PROTOCOL)
    if codec.config.get('protocol') in two_forward_protocols:
        is_v7_two_forward = codec.config.get('protocol') in (
            V7_TWO_FORWARD_FULLMASK_PROTOCOL, V7_TWO_FORWARD_EXPERT_PROTOCOL)
        # These variants always train the second pass.  The optional target
        # arguments are accepted for CUDA preflight compatibility only.
        if target_step is not None and target_step not in (0, 1):
            raise ValueError('V5 two-forward training positions are 0 or 1')
        noise_t = sample_uniform_t(adapter.device) if target_t is None else float(target_t)
        if not 0.0 <= noise_t <= 1.0:
            raise ValueError('V5 two-forward noise_t must be in [0,1]')
        if target_step == 0:
            # Preflight-only first-pass branch; production training always
            # uses the two-pass loss below.
            batch_size = adapter.batch['input_ids'].shape[0]
            if is_v7_two_forward:
                adapter.batch = dict(adapter.batch, v7_noise_time=1.0)
            mask = adapter.embedding.weight[adapter.compact_mask_id]
            features = torch.cat((adapter.embedding.weight[0].expand(batch_size, 1, -1),
                                  mask.expand(batch_size, 250, -1)), dim=1)
            ids = torch.full((batch_size, 251), adapter.compact_mask_id,
                             dtype=torch.long, device=adapter.device)
            ids[:, 0] = 0
            output = adapter(input_ids=ids, inputs_embeds=features)
            supervised = output.field_logits
            calls = 1
        else:
            expert_protocols = (TWO_FORWARD_EXPERT_PROTOCOL, V7_TWO_FORWARD_EXPERT_PROTOCOL)
            expert_actions = actions if codec.config.get('protocol') in expert_protocols else None
            output = two_forward_trajectory(adapter, noise_t=noise_t,
                                            expert_actions=expert_actions,
                                            physical_graph=is_v7_two_forward)
            supervised = output.field_logits
            calls = 2
        loss, metrics = codec.representation.loss(
            supervised, actions, locality_weight=codec.config['locality_weight'],
            action_loss_weight=codec.config.get('action_loss_weight', 1.0),
            check_bounds=model.training and torch.is_grad_enabled())
        metrics.update(model_calls=calls, refinement_t=1.0 - noise_t,
                       noise_t=noise_t, mask_embedding_weight=noise_t,
                       initialization_batch=int(codec.config.get('protocol') in
                                                (TWO_FORWARD_FULLMASK_PROTOCOL,
                                                 V7_TWO_FORWARD_FULLMASK_PROTOCOL)),
                       supervised_fraction=1.0, time_weight=1.0,
                       full_mask_ratio=codec.config['full_mask_ratio'])
        if is_v7_two_forward:
            metrics.update(graph_tau=noise_t * heat_time(codec.config), noise_conditioned=1.0)
        return loss, metrics
    calls = codec.config['refinement']['calls']
    continuous = codec.config.get('protocol') in (CONTINUOUS_REFINEMENT_PROTOCOL, V7_REFINEMENT_PROTOCOL)
    if target_step is None and continuous:
        initialization, sampled_t = sample_training_state(codec.config, adapter.device)
        step = 0 if initialization else calls - 1
        target_t = 0.0 if initialization else sampled_t
    elif target_step is None:
        # Preserve the legacy refinement contract for callers that do not
        # supply a sampled endpoint: supervise the final configured state.
        step = calls - 1
    else:
        step = target_step
    output = trajectory(adapter, calls, target_step=step, target_t=target_t)
    loss, metrics = codec.representation.loss(
        output.field_logits, actions, locality_weight=codec.config['locality_weight'],
        action_loss_weight=codec.config.get('action_loss_weight', 1.0),
        check_bounds=model.training and torch.is_grad_enabled())
    lam = feedback_lambda(codec.config, step, calls, target_t)
    metrics.update(model_calls=adapter.calls, trajectory_step=step, refinement_t=lam,
                   mask_embedding_weight=1.0 - lam, initialization_batch=int(step == 0),
                   supervised_fraction=1.0, time_weight=1.0,
                   full_mask_ratio=codec.config['full_mask_ratio'])
    if codec.config.get('protocol') == V7_REFINEMENT_PROTOCOL:
        metrics.update(noise_t=1.0 - lam, graph_tau=(1.0 - lam) * heat_time(codec.config))
    return loss, metrics
