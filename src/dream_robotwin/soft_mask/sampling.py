"""Use Dream's native entropy sampler; retain each field's distribution when revealed."""
from types import SimpleNamespace

import torch

from .bridge import ActionModelBridge
from .structural import arm_ambiguity
from dream_robotwin.soft_feedback.config import (STRUCTURAL_PROTOCOLS, V5_PROTOCOLS, REFINEMENT_PROTOCOLS,
                                                 DENOISING_PROTOCOL, V7_DENOISING_PROTOCOL, SOFT_SIMPLEX_PROTOCOL,
                                                 GRAPH_BRIDGE_PROTOCOL)


@torch.no_grad()
def sample_actions(model, codec, inputs, proprio, proprio_projector, calls=4, trace=None,
                   allow_refinement_call_override=False):
    from dreamvla.generation_utils import DreamVLGenerationMixin

    if not 1 <= calls <= 250 or inputs['input_ids'].shape[0] != 1:
        raise ValueError('Expected one observation and 1..250 native diffusion steps')
    device = inputs['input_ids'].device
    ids, positions = codec.tape.append(inputs['input_ids'][0].tolist())
    if len(ids) > codec.tokenizer.model_max_length:
        raise ValueError('Inference tape exceeds Dream context')
    batch = dict(inputs, input_ids=ids[None].to(device), action_positions=positions[None],
                 attention_mask=torch.ones_like(ids)[None].to(device), proprio=proprio)
    adapter = ActionModelBridge(model, codec, proprio_projector)
    adapter.set_batch(batch)
    if codec.config.get('protocol') == SOFT_SIMPLEX_PROTOCOL:
        from .simplex_diffusion import sample_actions as sample_simplex
        return sample_simplex(adapter, calls, trace=trace)
    if codec.config.get('protocol') == GRAPH_BRIDGE_PROTOCOL:
        from .graph_bridge import sample_actions as sample_graph
        return sample_graph(adapter, calls, trace=trace)
    if codec.config.get('protocol') in REFINEMENT_PROTOCOLS:
        from .refinement import trajectory
        expected = codec.config['refinement']['calls']
        if (codec.config.get('protocol') not in (DENOISING_PROTOCOL, V7_DENOISING_PROTOCOL)
                and calls != expected and not allow_refinement_call_override):
            raise ValueError(f'This refinement checkpoint was trained on a {expected}-call path; got {calls}')
        output = trajectory(adapter, calls, trace=trace)
        return codec.representation.decode(output.field_logits.float().softmax(-1))[0].cpu().numpy()
    if codec.config['feedback'] == 'soft_mask':
        from .runtime import make_head
        checkpoint = getattr(codec, 'transparency_checkpoint', None)
        if checkpoint is None:
            raise ValueError('Load a checkpoint including the trained TransparencyHead before inference')
        adapter.transparency = make_head(codec.config, adapter.compact_mask_id, device, checkpoint,
                                         tape=codec.tape).eval()

    if codec.config.get('protocol') in V5_PROTOCOLS:
        return sample_refinement(adapter, calls, trace)
    if codec.config.get('protocol') in STRUCTURAL_PROTOCOLS:
        return sample_structural(adapter, calls, trace)

    class NativeSampler:
        def __init__(self):
            self.device = device
            self.next_features = None
            self.previous_ids = None
            self.readout = torch.zeros(1, 250, 10, device=device)

        def get_input_embeddings(self):
            return adapter.embedding

        def prepare_inputs_for_generation(self, x, **kwargs):
            return dict(input_ids=x, inputs_embeds=self.next_features)

        def _update_model_kwargs_for_generation(self, outputs, kwargs):
            return kwargs

        def __call__(self, x, return_dict=True, inputs_embeds=None):
            self.previous_ids = x.clone()
            return adapter(input_ids=x, inputs_embeds=inputs_embeds)

        def tokens_hook(self, step, x, logits):
            if step is None:
                return x
            newly_visible = (self.previous_ids[:, 1:] == adapter.compact_mask_id) & (
                x[:, 1:] != adapter.compact_mask_id)
            current = codec.tape.field_logits(logits[:, 1:, :-1]).softmax(-1)
            self.readout[newly_visible] = current[newly_visible]
            if adapter.transparency is None:
                features = adapter.embedding(x)
            else:
                mixed = adapter.transparency(x, logits)
                features = mixed.to(adapter.embedding.weight.dtype) @ adapter.embedding.weight
            # Keep revealed DISTRIBUTIONS as context, as during training. The
            # native sampler still decides which slots become visible and when.
            visible = x[:, 1:] != adapter.compact_mask_id
            distribution_features = adapter.compact_probabilities(self.readout).to(
                adapter.embedding.weight.dtype) @ adapter.embedding.weight
            features[:, 1:] = torch.where(visible[..., None], distribution_features, features[:, 1:])
            self.next_features = features
            if trace is not None:
                partial = torch.where(visible[..., None], self.readout, current)
                trace.append(partial.cpu())
            return x

    sampler = NativeSampler()
    x = torch.full((1, 251), adapter.compact_mask_id, device=device, dtype=torch.long)
    x[:, 0] = 0
    generation = SimpleNamespace(output_history=False, return_dict_in_generate=False, max_length=251,
        mask_token_id=adapter.compact_mask_id, pad_token_id=0, steps=calls, eps=1e-3, alg='entropy',
        alg_temp=0., temperature=0., eos_penalty=0., top_p=None, top_k=None)
    result = DreamVLGenerationMixin._sample(
        sampler, x, generation, generation_tokens_hook_func=sampler.tokens_hook,
        generation_logits_hook_func=lambda step, ids, logits: logits)
    if (result == adapter.compact_mask_id).any():
        raise RuntimeError('Native diffusion sampler left action slots masked')
    return codec.representation.decode(sampler.readout)[0].cpu().numpy()


@torch.no_grad()
def sample_refinement(adapter, calls, trace=None):
    """Refine all 250 field distributions on every call.

    IDs remain MASK carriers for the whole trajectory.  The model receives a
    distribution embedding from the preceding call, so no field is revealed
    or frozen and the final readout is the distribution from the last call.
    """
    if not 1 <= calls <= 250:
        raise ValueError('V5 supports 1..250 full-field refinement calls')
    device, codec = adapter.device, adapter.codec
    x = torch.full((1, 251), adapter.compact_mask_id, device=device, dtype=torch.long)
    x[:, 0] = 0
    features = None
    readout = torch.zeros(1, 250, 10, device=device)
    for _ in range(calls):
        output = adapter(input_ids=x, inputs_embeds=features)
        current = output.field_logits.float().softmax(-1)
        readout = current
        if adapter.transparency is not None:
            # The official trainer's shift aligns each input slot with its
            # next-token logits; V5 then injects the complete distribution.
            shifted = torch.cat((output.logits[:, :1], output.logits[:, :-1]), 1)
            distribution = adapter.transparency(x, shifted)
        else:
            compact = adapter.compact_probabilities(current)
            dummy = torch.zeros((1, 1, compact.shape[-1]), device=device, dtype=compact.dtype)
            dummy[..., 0] = 1.0
            distribution = torch.cat((dummy, compact), dim=1)
        features = distribution.to(adapter.embedding.weight.dtype) @ adapter.embedding.weight
        if trace is not None:
            trace.append(readout.cpu())
    return codec.representation.decode(readout)[0].cpu().numpy()


@torch.no_grad()
def sample_structural(adapter, calls, trace=None):
    """Dream's linear transfer schedule, with 50 arm groups ordered by U.

    Native backbone forward and field decoding are shared with V3. Selection
    changes here because the native sampler ranks individual token entropy.
    """
    if not 1 <= calls <= 50:
        raise ValueError('V4 expects 1..50 steps for its 50 arm groups')
    device, codec = adapter.device, adapter.codec
    x = torch.full((1, 251), adapter.compact_mask_id, device=device, dtype=torch.long)
    x[:, 0] = 0
    visible = torch.zeros(1, 50, dtype=torch.bool, device=device)
    readout = torch.zeros(1, 250, 10, device=device)
    features = None
    times = torch.linspace(1, 1e-3, calls + 1, device=device)
    for step in range(calls):
        output = adapter(input_ids=x, inputs_embeds=features)
        current = output.field_logits.float().softmax(-1)
        scoring = torch.where(visible.repeat_interleave(5, -1)[..., None], readout, current)
        uncertainty = arm_ambiguity(scoring).masked_fill(visible, torch.inf)
        remaining = int((~visible).sum())
        quota = int(remaining * (1 - times[step + 1] / times[step])) if step < calls - 1 else remaining
        selected = uncertainty.argsort(dim=-1, stable=True)[:, :quota]
        newly_visible = torch.zeros_like(visible).scatter_(1, selected, True)
        newly_visible_fields = newly_visible.repeat_interleave(5, -1)
        readout[newly_visible_fields] = current[newly_visible_fields]
        visible |= newly_visible
        visible_fields = visible.repeat_interleave(5, -1)
        # IDs are layout carriers only; the complete stored distribution is
        # injected below for every revealed field, including gripper/magnitude.
        compact = adapter.compact_probabilities(current)
        x[:, 1:] = torch.where(visible_fields, compact.argmax(-1), adapter.compact_mask_id)
        if adapter.transparency is None:
            features = adapter.embedding(x)
        else:
            adapter.transparency.set_visible_probabilities(readout)
            shifted = torch.cat((output.logits[:, :1], output.logits[:, :-1]), 1)
            mixed = adapter.transparency(x, shifted)
            features = mixed.to(adapter.embedding.weight.dtype) @ adapter.embedding.weight
        distribution_features = adapter.compact_probabilities(readout).to(
            adapter.embedding.weight.dtype) @ adapter.embedding.weight
        features[:, 1:] = torch.where(visible_fields[..., None], distribution_features, features[:, 1:])
        if trace is not None:
            trace.append(torch.where(visible_fields[..., None], readout, current).cpu())
        if hasattr(adapter, 'sampling_trace'):
            adapter.sampling_trace.append(dict(visible=visible.clone(), uncertainty=uncertainty.clone(),
                                               committed=readout.clone()))
    if not visible.all():
        raise RuntimeError('V4 sampler left arm groups masked')
    return codec.representation.decode(readout)[0].cpu().numpy()
