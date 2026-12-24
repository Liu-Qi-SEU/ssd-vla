"""The agreed action objective, restricted to corrupted fields before upstream 1/t weighting."""
import torch
import torch.nn.functional as F


def clean_probabilities(representation, actions, *, check_bounds=True):
    """Exact clean input encoding; two magnitude anchors are INPUTS, never CE targets."""
    q, magnitude = representation.targets(actions, check_bounds=check_bounds)
    q = q.clone()
    shaped = q.reshape(*q.shape[:-2], 25, 2, 5, 10)
    for index, field in enumerate((1, 3)):
        coordinate = magnitude[..., index].clamp(0, 1) * 9
        low = coordinate.floor().long()
        fraction = coordinate - low
        shaped[..., field, :].scatter_add_(-1, low[..., None], (1 - fraction)[..., None])
        shaped[..., field, :].scatter_add_(-1, (low + 1).clamp_max(9)[..., None], fraction[..., None])
    return q, magnitude


def masked_action_loss(representation, logits, actions, mask, *, locality_weight=.1, check_bounds=True):
    q, target_magnitude = clean_probabilities(representation, actions, check_bounds=check_bounds)
    p = logits.float().softmax(-1)
    ce = []
    for field, size, selected in representation.groups(logits.device):
        if field in (0, 2, 4):
            per_slot = -(q[:, selected, :size] * F.log_softmax(logits[:, selected, :size].float(), -1)).sum(-1)
            # Mean over ALL slots, with visible slots zeroed. Upstream applies 1/t.
            ce.append((per_slot * mask[:, selected]).mean())
    soft_ce = torch.stack(ce).mean()
    shaped = p.reshape(-1, 25, 2, 5, 10)
    mag_p = shaped[..., [1, 3], :]
    mag_mask = mask.reshape(-1, 25, 2, 5)[..., [1, 3]]
    anchors = torch.arange(10, device=p.device, dtype=torch.float32) / 9
    mean = (mag_p * anchors).sum(-1)
    magnitude_mse = ((mean - target_magnitude).square() * mag_mask).mean()
    distance = (anchors - target_magnitude[..., None]).abs()
    locality = ((mag_p * F.relu(distance - 1 / 9).square()).sum(-1) * mag_mask).mean()
    # Visible fields are known context. They contribute neither targets for the
    # predicted distribution nor gradients through the coupled action readout.
    completed = torch.where(mask[..., None], p, q)
    decoded = representation.decode(completed)
    target = representation.canonicalize_actions(actions)
    scales = p.new_tensor(([representation.translation_radius] * 3 + [representation.rotation_radius] * 3 + [1.]) * 2)
    action_mse = ((decoded - target) / scales).square().mean()
    loss = soft_ce + magnitude_mse + locality_weight * locality + action_mse
    metrics = dict(soft_ce=soft_ce, magnitude_mse=magnitude_mse, magnitude_locality=locality,
                   action_mse=action_mse, masked_fraction=mask.float().mean())
    return loss, {key: float(value.detach()) for key, value in metrics.items()}
