import torch
from pathlib import Path

from dream_robotwin.soft_feedback.representation import FIELD_SIZES
from dream_robotwin.soft_mask.graph_bridge import diffuse, heat_kernel, prior, reverse_bridge


def test_graph_semigroup_and_stationary_state():
    for field, size in enumerate(FIELD_SIZES):
        k1 = heat_kernel(field, 0.3, device='cpu', dtype=torch.float64)
        k2 = heat_kernel(field, 0.7, device='cpu', dtype=torch.float64)
        full = heat_kernel(field, 1, device='cpu', dtype=torch.float64)
        uniform = torch.full((size,), 1 / size, dtype=torch.float64)
        assert torch.all(k1 >= -1e-12)
        torch.testing.assert_close(k1.sum(-1), torch.ones(size, dtype=torch.float64), atol=1e-12, rtol=0)
        torch.testing.assert_close(k1 @ k2, full, atol=1e-12, rtol=0)
        torch.testing.assert_close(uniform @ full, uniform, atol=1e-12, rtol=0)
        assert (full[0] - uniform).abs().sum() / 2 < 0.00054


def test_bayes_bridge_recovers_forward_marginals_and_endpoint():
    clean = prior(2, device='cpu', dtype=torch.float64)
    for field, size in enumerate(FIELD_SIZES):
        clean[:, field::5, :size] = torch.rand(2, 50, size, dtype=torch.float64)
        clean[:, field::5, :size] /= clean[:, field::5, :size].sum(-1, keepdim=True)
    _ = diffuse(clean, 0)
    current = diffuse(clean, 0.8)
    torch.testing.assert_close(reverse_bridge(current, clean, time=0.8, next_time=0.4),
                               diffuse(clean, 0.4), atol=1e-11, rtol=0)
    torch.testing.assert_close(reverse_bridge(current, clean, time=0.8, next_time=0),
                               clean, atol=1e-11, rtol=0)


def test_tiny_model_gradient_sampling_and_checkpoint(monkeypatch, tmp_path):
    from test_support import TinyVLA
    from test_soft_feedback import ToyTokenizer
    from dream_robotwin.soft_feedback.runtime import SoftFeedbackTokenizer, load_codec, save_metadata
    from dream_robotwin.soft_mask.graph_bridge import run_forward, sample_actions

    from test_support import load_test_method
    method = load_test_method(Path(__file__).resolve().parents[2] /
                              'configs/methods/ssd_vla_graph_bridge_experimental.yaml')
    codec = SoftFeedbackTokenizer(ToyTokenizer(), method)
    model = TinyVLA()
    from test_ssd_vla import create_trainer_or_skip
    trainer = create_trainer_or_skip(model, codec, None)
    batch = dict(input_ids=torch.ones(1, 3, dtype=torch.long), actions=torch.zeros(1, 25, 14))
    observed = []

    def fake_predict(vla, current_codec, data, features, device, projector):
        observed.append((data['v7_noise_time'], torch.is_grad_enabled(), features.detach().clone()))
        return current_codec.tape.field_logits(vla(features)[..., :len(current_codec.tape.union)])

    monkeypatch.setattr('dream_robotwin.soft_feedback.runtime.predict_logits', fake_predict)
    loss, metrics = run_forward(model, codec, batch, 'cpu', noise_t=.5)
    assert metrics['model_calls'] == 1 and torch.isfinite(loss) and observed[0][0:2] == (.5, True)
    loss.backward()
    assert model.output.weight.grad is not None and torch.isfinite(model.output.weight.grad).all()
    trainer.model.set_batch(batch)
    observed.clear()
    predictions = []
    decoded = sample_actions(trainer.model, 2, trace=predictions)
    assert decoded.shape == (25, 14) and torch.isfinite(torch.as_tensor(decoded)).all()
    assert len(predictions) == 2 and [row[:2] for row in observed] == [(1., False), (.5, False)]
    save_metadata(codec.config, codec.tokenizer, tmp_path, codec=codec)
    restored = load_codec(codec.tokenizer, tmp_path)
    assert restored.metadata()['format_version'] == 18
