"""V5 transparency: inject the complete predicted distribution at MASK sites.

This deliberately has no learned gate, confidence-to-lambda mapping, or top-k
truncation.  The upstream two-pass trainer still decides whether this head is
used for a batch; when it is used, every masked position receives the whole
legal vocabulary distribution at temperature one.
"""
import torch
from torch import nn
from torch.nn import functional as F


class PureDistributionTransparencyHead(nn.Module):
    def __init__(self, mask_token_id, trans_args):
        super().__init__()
        self.mask_token_id = int(mask_token_id)
        self.transparency_alg = getattr(trans_args, "transparency_alg", "pure_full_field_distribution")
        self.temperature = float(getattr(trans_args, "temperature", 1.0))
        if self.temperature != 1.0:
            raise ValueError("V5 uses a fixed temperature of 1.0")

    def forward(self, input_ids, logits_prelim):
        probabilities = F.softmax(logits_prelim.float() / self.temperature, dim=-1)
        one_hot = F.one_hot(input_ids, num_classes=logits_prelim.shape[-1]).to(probabilities.dtype)
        masked = input_ids.eq(self.mask_token_id).unsqueeze(-1)
        return torch.where(masked, probabilities, one_hot)

    def export_config(self):
        return {
            "transparency_alg": "pure_full_field_distribution",
            "temperature": 1.0,
            "feedback": "pure_distribution",
            "visible_embedding": "one_hot",
        }
