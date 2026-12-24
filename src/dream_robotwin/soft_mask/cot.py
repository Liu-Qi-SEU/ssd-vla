"""Joint H25 CoT discrete diffusion and V5 two-forward Action training."""
import torch
import torch.nn.functional as F

from dream_robotwin.soft_feedback.runtime import physical_actions
from .refinement import two_forward_trajectory


def block_attention_mask(block_ids, attention_mask):
    """Build Context -> CoT -> Action visibility; padding is never a visible key."""
    block_ids = block_ids.long()
    valid = attention_mask.bool() & (block_ids >= 0)
    query = block_ids.unsqueeze(2)
    key = block_ids.unsqueeze(1)
    allowed = (key <= query) & valid.unsqueeze(1)
    invalid_query = ~valid
    if invalid_query.any():
        diagonal = torch.eye(block_ids.shape[1], dtype=torch.bool, device=block_ids.device)[None]
        allowed |= diagonal & invalid_query.unsqueeze(-1)
    return allowed[:, None]


def _native_cart_loss(adapter, batch, device):
    ids = batch['input_ids'].to(device)
    target_mask = batch['cot_target_mask'].to(device)
    target_ids = ids.gather(1, batch['cot_predictor_positions'].to(device) + 1)
    predictor_positions = batch['cot_predictor_positions'].to(device)
    cot_target_mask = target_mask.gather(1, predictor_positions + 1)
    t = torch.rand(ids.shape[0], device=device)
    p_mask = 1e-3 + (1.0 - 1e-3) * t
    selected = (torch.rand_like(target_ids, dtype=torch.float32) < p_mask[:, None]) & cot_target_mask
    # Match Dream's forward_process while avoiding an empty-denominator batch.
    for row in range(len(selected)):
        if not selected[row].any():
            candidates = torch.where(cot_target_mask[row])[0]
            selected[row, candidates[torch.randint(len(candidates), (1,), device=device)]] = True
    noised_ids = ids.clone()
    absolute_target_positions = predictor_positions + 1
    rows = torch.arange(ids.shape[0], device=device)[:, None].expand_as(absolute_target_positions)
    noised_ids[rows[selected], absolute_target_positions[selected]] = adapter.codec.tape.mask_id

    attention = batch['attention_mask'].to(device).clone()
    block_ids = batch['block_ids'].to(device).clone()
    action_block = block_ids == 2
    attention[action_block] = 0
    block_ids[action_block] = -1
    base_model = adapter.vla.module if hasattr(adapter.vla, 'module') else adapter.vla
    proprio = batch['proprio'].to(device=device, dtype=torch.float32).reshape(ids.shape[0], 14)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        output = adapter.vla(
            input_ids=noised_ids,
            attention_mask=attention,
            block_ids=block_ids,
            pixel_values=batch['pixel_values'].to(device=device, dtype=next(adapter.vla.parameters()).dtype),
            image_grid_thw=batch['image_grid_thw'].to(device),
            proprio=proprio,
            proprio_projector=adapter.proprio_projector,
            logits_positions=predictor_positions,
            use_cache=False,
            return_dict=True,
        )
    logits = output.logits.float()
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target_ids.reshape(-1), reduction='none')
    ce = ce.reshape_as(target_ids)

    sequence_length = ids.shape[1]
    distance = torch.arange(sequence_length, device=device)
    distance = (distance[:, None] - distance[None, :]).abs()
    cart_p = float(adapter.codec.config['cot']['cart_p'])
    weights = (cart_p * ((1.0 - cart_p) ** (distance.float() - 1)) * 0.5)
    weights.masked_fill_(distance == 0, 0.0)
    full_loss_mask = torch.zeros_like(ids, dtype=torch.bool)
    full_loss_mask.scatter_(1, predictor_positions, selected)
    native_valid = attention.bool() & (block_ids >= 0)
    non_mask = (native_valid & ~full_loss_mask).float()
    cart = non_mask @ weights
    selected_weights = cart.gather(1, predictor_positions)
    loss = (ce * selected_weights * selected).sum() / selected.sum()
    return loss, dict(cot_mask_ratio=float(selected.sum().item() / cot_target_mask.sum().item()),
                      cot_tokens=int(selected.sum().item()),
                      cot_time=float(t.mean().item()))


def run_cot_action_forward(model, codec, batch, device, proprio_projector=None):
    """Use the Backbone native CART text objective and the unchanged V5 Action loss."""
    device = torch.device(f'cuda:{device}' if isinstance(device, int) else device)
    protocol = codec.config.get('protocol')
    if not codec.is_cot or protocol not in ('self_refinement_v5_2f_fullmask',
                                             'self_refinement_v7_2f_fullmask'):
        raise ValueError('CoT training requires the reviewed V5 or V7 2F-FullMask Action protocol')
    from dream_robotwin.soft_mask.runtime import create_trainer
    trainer = getattr(codec, '_official_trainer', None)
    if trainer is None:
        trainer = create_trainer(model, codec, proprio_projector, learning_rate=1e-4,
                                 vision_learning_rate=1e-5 if codec.config.get('training_vision_mode') == 'full' else None)
    adapter = trainer.model
    cot_loss, cot_metrics = _native_cart_loss(adapter, batch, device)
    actions = physical_actions(batch['actions'].to(device=device, dtype=torch.float32), codec.config)
    # Refinement inputs come only from the model's own distribution.
    # Keep expert actions exclusively in the loss, as in the native V5 path.
    adapter.set_batch(batch, check_bounds=model.training)
    from .refinement import sample_uniform_t
    noise_t = sample_uniform_t(device)
    output = two_forward_trajectory(
        adapter, noise_t=noise_t,
        physical_graph=protocol == 'self_refinement_v7_2f_fullmask')
    action_loss, action_metrics = codec.representation.loss(
        output.field_logits, actions, locality_weight=codec.config['locality_weight'],
        action_loss_weight=codec.config.get('action_loss_weight', 1.0),
        check_bounds=model.training and torch.is_grad_enabled())
    total = cot_loss + action_loss
    metrics = {f'action_{key}': value for key, value in action_metrics.items()}
    metrics.update(loss_value=float(total.detach().item()),
                   cot_loss_value=float(cot_loss.detach().item()),
                   action_loss_value=float(action_loss.detach().item()),
                   model_calls=3, refinement_t=1.0 - noise_t,
                   noise_t=noise_t, supervised_fraction=1.0,
                   mask_embedding_weight=noise_t, initialization_batch=1, time_weight=1.0,
                   full_mask_ratio=1.0, **cot_metrics)
    return total, metrics
