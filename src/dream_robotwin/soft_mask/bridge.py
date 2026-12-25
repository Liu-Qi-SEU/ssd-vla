"""The multimodal action bridge shared by standalone inference and training."""
from types import SimpleNamespace

import torch
from torch import nn

from dream_robotwin.soft_feedback.config import STRUCTURAL_PROTOCOLS
from .loss import clean_probabilities, masked_action_loss


class ActionModelBridge(nn.Module):
    def __init__(self, model, codec, proprio_projector):
        super().__init__()
        self.vla, self.proprio_projector, self.codec = model, proprio_projector, codec
        from dream_robotwin.soft_feedback.runtime import input_embedding
        weight = input_embedding(model).weight
        self.native_ids = torch.cat((codec.tape.union, torch.tensor([codec.tape.mask_id]))).to(weight.device)
        self.compact_mask_id = len(self.native_ids) - 1
        self.embedding = nn.Embedding.from_pretrained(weight[self.native_ids].detach().clone(), freeze=True)
        self.config = SimpleNamespace(mask_token_id=self.compact_mask_id)
        self.calls = 0
        self.metrics = {}
        self.transparency = None

    def __repr__(self):
        return 'ActionModelBridge(Dream-VL, three RGB views, proprio, 250 action fields)'

    @property
    def device(self):
        return self.embedding.weight.device

    def get_input_embeddings(self):
        return self.embedding

    def compact_probabilities(self, field_probabilities):
        result = field_probabilities.new_zeros(*field_probabilities.shape[:-1], len(self.native_ids))
        for field, size, selected in self.codec.representation.groups(self.device):
            columns = self.codec.tape.union_indices[field].to(self.device)
            values = result[:, selected]
            values[:, :, columns] = field_probabilities[:, selected, :size]
            result[:, selected] = values
        return result

    def compact_logits(self, field_logits):
        result = field_logits.new_full((*field_logits.shape[:-1], len(self.native_ids)), -torch.inf)
        for field, size, selected in self.codec.representation.groups(self.device):
            columns = self.codec.tape.union_indices[field].to(self.device)
            values = result[:, selected]
            values[:, :, columns] = field_logits[:, selected, :size]
            result[:, selected] = values
        # A leading visible dummy token makes upstream's native -1 logit shift
        # line up exactly with our 250 already-selected action logits.
        return torch.cat((result, torch.zeros_like(result[:, :1])), dim=1)

    def set_batch(self, batch, actions=None, *, check_bounds=True):
        self.batch, self.actions, self.check_bounds = batch, actions, check_bounds
        self.calls = 0
        if self.transparency is not None and self.codec.config.get('protocol') in STRUCTURAL_PROTOCOLS:
            self.transparency.set_visible_probabilities(None)
        if actions is not None:
            q, _ = clean_probabilities(self.codec.representation, actions, check_bounds=check_bounds)
            if self.transparency is not None and self.codec.config.get('protocol') in STRUCTURAL_PROTOCOLS:
                self.transparency.set_visible_probabilities(q)
            compact = self.compact_probabilities(q)
            self.clean_features = compact.to(self.embedding.weight.dtype) @ self.embedding.weight
            # Visible IDs are layout carriers. Their embeddings are restored to
            # the exact clean DISTRIBUTION below, including non-axis directions.
            clean_ids = compact.argmax(-1)
            return torch.cat((torch.zeros_like(clean_ids[:, :1]), clean_ids), dim=1)

    def forward(self, input_ids=None, inputs_embeds=None, mask_idx=None, labels=None, **kwargs):
        from dream_robotwin.soft_feedback.runtime import predict_logits
        if inputs_embeds is None:
            features = self.embedding(input_ids)[:, 1:]
        else:
            features = inputs_embeds[:, 1:]
        if self.actions is not None:
            features = torch.where(mask_idx[:, 1:, None], features, self.clean_features)
        logits = predict_logits(self.vla, self.codec, self.batch, features, self.device, self.proprio_projector)
        self.calls += 1
        loss = None
        if labels is not None:
            loss, self.metrics = masked_action_loss(
                self.codec.representation, logits, self.actions, mask_idx[:, 1:],
                locality_weight=self.codec.config['locality_weight'], check_bounds=self.check_bounds)
        return SimpleNamespace(logits=self.compact_logits(logits), loss=loss, field_logits=logits,
                               hidden_states=None, inputs_embeds=torch.cat((
                                   self.embedding.weight[0][None, None].expand(features.shape[0], 1, -1), features), 1))
