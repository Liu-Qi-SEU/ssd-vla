"""V4: field distributions, structural ambiguity and one shared arm gate.

This measures incompatible directions, not uncertainty about prediction error.
An arbitrary mixture across different axes is a valid canonical direction.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

PROTOCOL = 'structural_soft_mask_v4'


def _xlogx(x):
    return x * x.clamp_min(torch.finfo(x.dtype).tiny).log()


def direction_ambiguity(probabilities):
    p = probabilities.float()
    still = p[..., 6]
    pairs = p[..., :6].reshape(*p.shape[:-1], 3, 2)
    mass = pairs.sum(-1)
    # m*h(p+/m) = m*log(m) - p+*log(p+) - p-*log(p-).
    conflict = (_xlogx(mass) - _xlogx(pairs).sum(-1)).sum(-1)
    still_move = -_xlogx(still) - _xlogx((1 - still).clamp_min(0))
    return ((still_move + conflict) / math.log(3)).clamp(0, 1)


def arm_ambiguity(field_probabilities):
    grouped = field_probabilities.reshape(*field_probabilities.shape[:-2], 50, 5, 10)
    return torch.maximum(direction_ambiguity(grouped[..., 0, :7]),
                         direction_ambiguity(grouped[..., 2, :7]))


class StructuralTransparencyHead(nn.Module):
    def __init__(self, mask_token_id, tape, protocol=PROTOCOL):
        super().__init__()
        self.mask_token_id = mask_token_id
        self.protocol = protocol
        self.raw_scale = nn.Parameter(torch.tensor(0., dtype=torch.float32))
        columns = torch.zeros(250, 10, dtype=torch.long)
        legal = torch.zeros(250, 10, dtype=torch.bool)
        for field, size, slots in tape.representation.groups():
            columns[slots, :size] = tape.union_indices[field]
            legal[slots, :size] = True
        self.register_buffer('columns', columns, persistent=False)
        self.register_buffer('legal', legal, persistent=False)
        self.clean_probabilities = None
        self.last_metrics = {}

    @property
    def scale(self):
        return self.raw_scale.sigmoid()

    def set_visible_probabilities(self, probabilities):
        self.clean_probabilities = probabilities

    def forward(self, input_ids, logits_prelim):
        # Bridge logits already exclude illegal tokens for EACH field. No top-k
        # or temperature adjustment: every legal field probability is retained.
        probabilities = logits_prelim.float().softmax(-1)
        field_p = probabilities[:, 1:].gather(-1, self.columns[None].expand(input_ids.shape[0], -1, -1))
        field_p = field_p.masked_fill(~self.legal[None], 0)
        masked = input_ids[:, 1:] == self.mask_token_id
        if self.clean_probabilities is not None:
            # Only visible fields can use their known clean distribution. In
            # particular a masked direction never reads its expert target.
            field_p = torch.where(masked[..., None], field_p, self.clean_probabilities)
        uncertainty = arm_ambiguity(field_p)
        arm_lambda = self.scale * (1 - uncertainty)
        weights = torch.cat((arm_lambda.new_zeros(input_ids.shape[0], 1),
                             arm_lambda.repeat_interleave(5, -1)), -1)
        weights = weights * (input_ids == self.mask_token_id)
        with torch.no_grad():
            selected = weights[:, 1:][masked]
            self.last_metrics = dict(structural_ambiguity_mean=float(uncertainty.mean()),
                feedback_lambda_mean=float(selected.mean()) if selected.numel() else 0.,
                feedback_lambda_max=float(selected.max()) if selected.numel() else 0.)
        return ((1 - weights[..., None]) * F.one_hot(input_ids, probabilities.shape[-1])
                + weights[..., None] * probabilities)

    def export_config(self):
        return dict(protocol=self.protocol, transparency_alg='full_field_distribution',
                    transparency_scale=float(self.scale.detach()), temperature=1.,
                    uncertainty='still_move_plus_within_axis_conflict_over_ln3',
                    arm_uncertainty='max_translation_rotation', gate='scale*(1-U_arm)',
                    reveal_unit='timestep_arm_five_fields', reveal_order='ascending_U_arm')
