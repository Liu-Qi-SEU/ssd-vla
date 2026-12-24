"""Thin VLA bridge to upstream dLLMTrainer.compute_loss and TransparencyHead.

Dream's existing RLDS/checkpoint/DDP loop owns optimization steps. Upstream owns
corruption, the optional no-grad preliminary pass, soft mixing and 1/t weighting.
Only the action suffix is represented in a compact native-token vocabulary;
visual/text/proprio inputs are re-injected by Dream on EVERY forward.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from transformers import TrainingArguments

from .loss import clean_probabilities, masked_action_loss
from .upstream import interfaces
from .structural import StructuralTransparencyHead
from .v5 import PureDistributionTransparencyHead
from dream_robotwin.soft_feedback.config import STRUCTURAL_PROTOCOLS, FIXED_PROTOCOLS, V5_PROTOCOLS, REFINEMENT_PROTOCOLS

OfficialTrainer, OfficialCollator, CollatorConfig, TransparencyHead, get_th_kwargs = interfaces()
PROTOCOL = 'official_soft_mask_v1'


class TransparencyDDP(DistributedDataParallel):
    """Expose upstream head properties while synchronizing its own gradients."""
    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__('module'), name)


def make_head(config, mask_id, device, checkpoint=None, *, distributed=False, tape=None):
    if config.get('protocol') in V5_PROTOCOLS:
        head = PureDistributionTransparencyHead(mask_id, SimpleNamespace(**config['soft_mask'])).to(device)
    elif config.get('protocol') in STRUCTURAL_PROTOCOLS:
        if tape is None:
            raise ValueError('V4 requires the checkpoint field token layout')
        head = StructuralTransparencyHead(mask_id, tape, protocol=config['protocol']).to(device)
    else:
        head = TransparencyHead(mask_id, SimpleNamespace(**config['soft_mask'])).to(device)
    if checkpoint is not None:
        head.load_state_dict(torch.load(Path(checkpoint) / 'transparency_head.pt', map_location=device, weights_only=True))
    if (distributed and torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1
            and any(parameter.requires_grad for parameter in head.parameters())):
        head = TransparencyDDP(head, device_ids=[device.index] if device.type == 'cuda' else None,
                               find_unused_parameters=True)
    return head


def head_config(adapter):
    head = adapter.transparency
    if isinstance(head, TransparencyDDP):
        head = head.module
    if isinstance(head, StructuralTransparencyHead):
        return head.export_config()
    if isinstance(head, PureDistributionTransparencyHead):
        return head.export_config()
    return get_th_kwargs(adapter)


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


class VLAOfficialTrainer(OfficialTrainer):
    # This bridge is called from Dream's existing outer training loop. Do not
    # move or wrap its already-placed Dream/proprio DDP modules a second time.
    def _move_model_to_device(self, model, device):
        pass

    def _do_softmasking(self, batch_seed):
        active = super()._do_softmasking(batch_seed)
        # Different ranks must take the same branch when the head has its own DDP.
        if torch.distributed.is_initialized():
            value = torch.tensor(bool(active), device=self.model.device)
            torch.distributed.broadcast(value, src=0)
            active = bool(value)
        self.softmasking_active = bool(active)
        return active

    def log_transparency(self, x_t, logits, p_mask):
        # The outer Dream logger records these metrics once per optimizer step.
        pass


class V5Collator(OfficialCollator):
    """Official masking with an explicit 50% all-action-MASK branch."""

    def __init__(self, *args, full_mask_ratio=0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.full_mask_ratio = float(full_mask_ratio)
        if not 0.0 <= self.full_mask_ratio <= 1.0:
            raise ValueError("full_mask_ratio must be in [0,1]")
        self.last_full_mask = False

    def forward_process(self, batch, batch_seed=None, eps=1e-3):
        device = batch["input_ids"].device
        prompt_lengths = batch["prompt_lengths"].long()
        input_ids = batch["input_ids"]
        probability = torch.rand((), device=device)
        use_full = bool(probability < self.full_mask_ratio)
        self.last_full_mask = use_full
        if not use_full:
            return super().forward_process(batch, batch_seed=batch_seed, eps=eps)

        positions = torch.arange(input_ids.shape[1], device=device).unsqueeze(0)
        prompt = positions < prompt_lengths.unsqueeze(1)
        mask_indices = ~prompt
        noisy = input_ids.masked_fill(mask_indices, int(self.mask_token_id))
        labels = input_ids.clone().masked_fill(~mask_indices, -100)
        # t=1 is the endpoint of the official p_mask=eps+(1-eps)t schedule.
        p_mask = input_ids.new_tensor(1.0, dtype=torch.float32)
        dsigma = input_ids.new_tensor(1.0, dtype=torch.float32)
        return noisy, labels, mask_indices, p_mask, dsigma


def create_trainer(model, codec, proprio_projector, *, learning_rate=1e-4,
                   vision_learning_rate=None, checkpoint=None):
    adapter = ActionModelBridge(model, codec, proprio_projector)
    if codec.config.get('protocol') in REFINEMENT_PROTOCOLS:
        from .refinement import RefinementTrainer
        trainer = RefinementTrainer(adapter, learning_rate, vision_learning_rate)
        codec._official_trainer = trainer
        return trainer
    collator_class = V5Collator if codec.config.get('protocol') in V5_PROTOCOLS else OfficialCollator
    collator_kwargs = dict(
        mask_token_id=adapter.compact_mask_id, softmasking=codec.config['feedback'] == 'soft_mask',
        softmasking_prob=codec.config['soft_mask']['softmasking_prob'],
        min_prob=codec.config['soft_mask']['min_prob'], max_prob=codec.config['soft_mask']['max_prob'])
    collator = collator_class(SimpleNamespace(mask_token_id=adapter.compact_mask_id), CollatorConfig(**collator_kwargs),
                              **({'full_mask_ratio': codec.config['full_mask_ratio']} if collator_class is V5Collator else {}))
    if collator.softmasking:
        adapter.transparency = make_head(codec.config, adapter.compact_mask_id, adapter.device,
                                         checkpoint, distributed=True, tape=codec.tape)
    args = TrainingArguments(output_dir='/tmp/dream-robotwin-official-soft-mask', report_to=[],
                             learning_rate=learning_rate, logging_steps=10, remove_unused_columns=False,
                             use_cpu=adapter.device.type == 'cpu', disable_tqdm=True)
    trainer = VLAOfficialTrainer(model=adapter, args=args, data_collator=collator, loss_calc='model_weighted')
    codec._official_trainer = trainer
    return trainer


def run_forward(model, codec, batch, device, proprio_projector=None):
    if codec.config.get('protocol') in REFINEMENT_PROTOCOLS:
        from dream_robotwin.soft_feedback.config import SOFT_SIMPLEX_PROTOCOL, GRAPH_BRIDGE_PROTOCOL
        if codec.config.get('protocol') == SOFT_SIMPLEX_PROTOCOL:
            from .simplex_diffusion import run_forward as simplex_forward
            return simplex_forward(model, codec, batch, device, proprio_projector)
        if codec.config.get('protocol') == GRAPH_BRIDGE_PROTOCOL:
            from .graph_bridge import run_forward as graph_forward
            return graph_forward(model, codec, batch, device, proprio_projector)
        from .refinement import run_forward as refinement_forward
        return refinement_forward(model, codec, batch, device, proprio_projector)
    from dream_robotwin.soft_feedback.runtime import physical_actions
    trainer = getattr(codec, '_official_trainer', None)
    if trainer is None:
        trainer = create_trainer(model, codec, proprio_projector)
    adapter = trainer.model
    adapter.training = model.training
    actions = physical_actions(batch['actions'].to(device=device, dtype=torch.float32), codec.config)
    clean_ids = adapter.set_batch(batch, actions, check_bounds=model.training and torch.is_grad_enabled())
    prompt_lengths = torch.ones(clean_ids.shape[0], device=adapter.device, dtype=torch.long)
    noise_options = ({'eps': codec.config['noise_epsilon']}
                     if codec.config.get('protocol') in FIXED_PROTOCOLS else {})
    noisy, labels, mask, p_mask, dsigma = trainer.data_collator.forward_process(
        dict(input_ids=clean_ids, prompt_lengths=prompt_lengths), **noise_options)
    labels, noisy, mask = trainer.data_collator.add_at_least_one_mask(labels, noisy, prompt_lengths, mask)
    # This is the actual upstream compute_loss, not a local rollout implementation.
    loss = trainer.compute_loss(adapter, dict(input_ids=noisy, labels=labels, mask_idx=mask,
                                              dsigma=dsigma, p_mask=p_mask))
    metrics = dict(adapter.metrics, loss_value=float(loss.detach()), model_calls=adapter.calls,
                   p_mask=float(p_mask), time_weight=float(dsigma), softmasking_on=int(trainer.softmasking_active))
    if isinstance(trainer.data_collator, V5Collator):
        metrics.update(full_mask_batch=int(trainer.data_collator.last_full_mask),
                       full_mask_ratio=float(trainer.data_collator.full_mask_ratio))
    if codec.config.get('protocol') in FIXED_PROTOCOLS:
        metrics.update(noise_t=float(dsigma.reciprocal()),
                       allmask_fraction=float(mask[:, 1:].all(-1).float().mean()))
    if adapter.transparency is not None:
        params = head_config(adapter)
        metrics.update({key: params[key] for key in ('transparency_scale', 'transparency_centre',
                       'transparency_steepness') if key in params})
        if codec.config.get('protocol') in STRUCTURAL_PROTOCOLS and trainer.softmasking_active:
            metrics.update(adapter.transparency.last_metrics)
    return loss, metrics


def save_state(trainer, directory):
    adapter = trainer.model
    if adapter.codec.config.get('protocol') in REFINEMENT_PROTOCOLS:
        options = dict(adapter.codec.config['refinement'], full_mask_ratio=adapter.codec.config['full_mask_ratio'])
        (Path(directory) / 'refinement_config.json').write_text(json.dumps(options, indent=2) + '\n')
        return
    head = adapter.transparency
    if head is not None:
        head = head.module if hasattr(head, 'module') else head
        torch.save(head.state_dict(), Path(directory) / 'transparency_head.pt')
    (Path(directory) / 'transparency_config.json').write_text(json.dumps(head_config(adapter), indent=2) + '\n')
