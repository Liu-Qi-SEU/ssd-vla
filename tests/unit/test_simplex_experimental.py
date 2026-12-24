"""Numerical checks for the independent soft-endpoint Simplex Diffusion candidate."""

import pytest
import torch
from pathlib import Path

from dream_robotwin.soft_mask.simplex_diffusion import forward_sample, prior, reverse_bridge


def _clean(batch=128):
    q = torch.zeros(batch, 250, 10, dtype=torch.float64)
    for field, size in enumerate((7, 10, 7, 10, 2)):
        q[:, field::5, 0] = .4
        q[:, field::5, 1] = .6
    return q


def _check(state):
    for field, size in enumerate((7, 10, 7, 10, 2)):
        p = state[:, field::5]
        torch.testing.assert_close(p[..., :size].sum(-1), torch.ones_like(p[..., 0]), atol=1e-10, rtol=0)
        assert not p[..., size:].any()
        assert (p >= 0).all() and torch.isfinite(p).all()


def test_endpoints_and_invalid_candidates():
    torch.manual_seed(11)
    q = _clean(4)
    torch.testing.assert_close(forward_sample(q, time=0, epsilon=4), q)
    _check(prior(4, epsilon=4, device='cpu', dtype=torch.float64))
    _check(forward_sample(q, time=.5, epsilon=4))
    torch.testing.assert_close(reverse_bridge(q, q, time=.5, next_time=0, epsilon=4), q)
    with pytest.raises(ValueError, match='Invalid padded'):
        q[:, 0, 9] = 1
        forward_sample(q, time=.5, epsilon=4)


def test_oracle_bridge_matches_dirichlet_marginal_for_soft_clean():
    # Multi-sample mean/variance checks cover the Beta/Dirichlet bridge and
    # its non-one-hot endpoint; each field has a different valid vocabulary.
    torch.manual_seed(78)
    q = _clean(2048)
    t, s, eps = .75, .25, 4.0
    p_t = forward_sample(q, time=t, epsilon=eps)
    p_s_bridge = reverse_bridge(p_t, q, time=t, next_time=s, epsilon=eps)
    p_s_direct = forward_sample(q, time=s, epsilon=eps)
    _check(p_s_bridge)
    for field, size in enumerate((7, 10, 7, 10, 2)):
        bridge = p_s_bridge[:, field, :size]
        direct = p_s_direct[:, field, :size]
        assert torch.max((bridge.mean(0) - direct.mean(0)).abs()) < .02
        assert torch.max((bridge.var(0) - direct.var(0)).abs()) < .015


def test_reverse_uses_current_state_and_does_not_leak_padded_mass():
    torch.manual_seed(2)
    q = _clean(3)
    p_t = forward_sample(q, time=.8, epsilon=4)
    torch.manual_seed(99)
    a = reverse_bridge(p_t, q, time=.8, next_time=.4, epsilon=4)
    altered = p_t.clone()
    altered[:, 0, :7] = altered[:, 0, :7].flip(-1)
    torch.manual_seed(99)
    b = reverse_bridge(altered, q, time=.8, next_time=.4, epsilon=4)
    assert not torch.allclose(a[:, 0, :7], b[:, 0, :7])
    torch.testing.assert_close(a[:, 1:], b[:, 1:])
    _check(a)


def test_tiny_model_one_gradient_step_sampler_and_checkpoint(monkeypatch, tmp_path):
    from test_support import TinyVLA
    from test_soft_feedback import ToyTokenizer
    from dream_robotwin.soft_feedback.runtime import SoftFeedbackTokenizer, load_codec, save_metadata
    from dream_robotwin.soft_mask.simplex_diffusion import run_forward, sample_actions

    from test_support import load_test_method
    method = load_test_method(Path(__file__).resolve().parents[2] /
                              'configs/methods/ssd_vla_simplex_experimental.yaml')
    codec = SoftFeedbackTokenizer(ToyTokenizer(), method)
    assert codec.tape.metadata()['noise_condition']['time_convention'] == 't=1_dirichlet_prior_t=0_soft_clean'
    model = TinyVLA()
    from test_ssd_vla import create_trainer_or_skip
    trainer = create_trainer_or_skip(model, codec, None)
    batch = dict(input_ids=torch.ones(1, 3, dtype=torch.long), actions=torch.zeros(1, 25, 14))
    viewed = []

    def fake_predict(vla, current_codec, data, features, device, projector):
        viewed.append((data['v7_noise_time'], torch.is_grad_enabled(), features.detach().clone()))
        return current_codec.tape.field_logits(vla(features)[..., :len(current_codec.tape.union)])

    monkeypatch.setattr('dream_robotwin.soft_feedback.runtime.predict_logits', fake_predict)
    loss, metrics = run_forward(model, codec, batch, 'cpu', noise_t=.5)
    assert metrics['model_calls'] == 1 and torch.isfinite(loss) and viewed[0][0:2] == (.5, True)
    loss.backward()
    assert model.output.weight.grad is not None and torch.isfinite(model.output.weight.grad).all()
    optimizer = trainer.create_optimizer()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    viewed.clear()
    trainer.model.set_batch(batch)
    predictions = []
    decoded = sample_actions(trainer.model, 2, trace=predictions)
    assert decoded.shape == (25, 14) and torch.isfinite(torch.as_tensor(decoded)).all()
    assert len(predictions) == 2 and [record[:2] for record in viewed] == [(1., False), (.5, False)]

    save_metadata(codec.config, codec.tokenizer, tmp_path, official_trainer=trainer)
    restored = load_codec(codec.tokenizer, tmp_path)
    assert restored.metadata()['format_version'] == 17
    assert restored.config['protocol'] == 'soft_simplex_diffusion'

    no_trainer = tmp_path / 'without_trainer'
    no_trainer.mkdir()
    save_metadata(codec.config, codec.tokenizer, no_trainer, codec=codec)
    assert load_codec(codec.tokenizer, no_trainer).metadata()['format_version'] == 17
