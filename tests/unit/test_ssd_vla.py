"""SSD-VLA graph geometry, train/inference agreement and checkpoint contracts."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from test_support import TinyVLA, load_test_method
from test_soft_feedback import ToyTokenizer
from test_support import predict
from dream_robotwin.soft_feedback.config import (validate_refinement,
                                                V7_TWO_FORWARD_FULLMASK_PROTOCOL,
                                                V7_TWO_FORWARD_EXPERT_PROTOCOL)
from dream_robotwin.soft_feedback.runtime import SoftFeedbackTokenizer, save_metadata, load_codec
from dream_robotwin.soft_mask.refinement import feedback_lambda, trajectory, run_forward, state_features
from dream_robotwin.soft_mask.refinement import sample_training_state
from dream_robotwin.soft_mask.denoising import run_forward as denoising_forward
from dream_robotwin.soft_mask.denoising import sample_noise_time
from dream_robotwin.soft_mask.loss import clean_probabilities
from dream_robotwin.soft_mask.v7 import graph_corrupt, noise_time_features, _heat_kernel

ROOT = Path(__file__).resolve().parents[2]


def get_create_trainer_or_skip():
    try:
        from dream_robotwin.soft_mask.runtime import create_trainer
    except Exception as exc:
        pytest.skip(f"compatible Dream-VLX training backend is unavailable: {type(exc).__name__}: {exc}")
    return create_trainer


def create_trainer_or_skip(*args):
    return get_create_trainer_or_skip()(*args)


def setup(kind):
    torch.set_num_threads(1)
    config_name = {'refinement': 'ssd_vla_iterative.yaml',
                   'denoising': 'ssd_vla_denoising.yaml'}[kind]
    codec = SoftFeedbackTokenizer(ToyTokenizer(), load_test_method(ROOT / f'configs/methods/{config_name}'))
    model = TinyVLA()
    trainer = create_trainer_or_skip(model, codec, None)
    actions = torch.zeros(1, 25, 14)
    actions[..., 0:2] = .001
    batch = dict(input_ids=torch.ones(1, 3, dtype=torch.long), actions=actions)
    return model, codec, trainer, batch


@pytest.mark.parametrize('kind', ['refinement', 'denoising'])
def test_current_defaults_remove_initialization_supervision_but_load_old_ratio(kind, tmp_path):
    _, codec, trainer, _ = setup(kind)
    assert codec.config['full_mask_ratio'] == 0.0
    assert codec.config['training_state'].startswith('0_all_mask_initialization_1_uniform_')
    # Old checkpoints retain their saved branch probability and remain loadable.
    codec.config['full_mask_ratio'] = .5
    validate_refinement(codec.config)
    save_metadata(codec.config, codec.tokenizer, tmp_path, official_trainer=trainer)
    assert load_codec(codec.tokenizer, tmp_path).config['full_mask_ratio'] == .5
    for invalid in (-.01, 1.01, float('nan')):
        with pytest.raises(ValueError):
            validate_refinement(dict(codec.config, full_mask_ratio=invalid))


@pytest.mark.parametrize('kind', ['refinement', 'denoising'])
def test_zero_ratio_uniform_samples_and_default_forward_counts(kind, monkeypatch):
    model, codec, _, batch = setup(kind)
    # Exercise near both endpoints, including a zero-valued branch draw.
    for endpoint in (0., .37, .999999):
        draws = iter((0., endpoint))
        monkeypatch.setattr(torch, 'rand', lambda *args, **kwargs: torch.tensor(next(draws)))
        if kind == 'refinement':
            initialization, sampled = sample_training_state(codec.config, 'cpu')
            assert initialization is False
        else:
            sampled = sample_noise_time(codec.config, 'cpu')
        assert sampled == pytest.approx(endpoint)
    draws = iter((0., .37))
    modes = []

    def probe(*args):
        modes.append(torch.is_grad_enabled())
        return predict(*args)

    monkeypatch.setattr('dream_robotwin.soft_feedback.runtime.predict_logits', probe)
    forward = run_forward if kind == 'refinement' else denoising_forward
    loss, metrics = forward(model, codec, batch, 'cpu')
    assert modes == ([False] * 9 + [True] if kind == 'refinement' else [True])
    assert metrics['initialization_batch'] == 0
    assert metrics['full_mask_ratio'] == 0
    loss.backward()
    assert torch.isfinite(model.output.weight.grad).all()


def test_kernels_preserve_mass_still_and_gripper():
    _, codec, _, batch = setup('refinement')
    clean, _ = clean_probabilities(codec.representation, batch['actions'])
    corrupted = graph_corrupt(clean, codec.representation, .63)
    torch.testing.assert_close(corrupted.sum(-1), torch.ones(1, 250))
    assert corrupted.min() >= -1e-7
    torch.testing.assert_close(corrupted[:, 4::5], clean[:, 4::5])
    torch.testing.assert_close(corrupted[:, 0::5, 6], clean[:, 0::5, 6])
    torch.testing.assert_close(corrupted[:, 2::5, 6], clean[:, 2::5, 6])
    assert not torch.allclose(corrupted, clean)
    for size, kind in ((7, 'translation'), (10, 'magnitude')):
        a = _heat_kernel(size, kind, .3, 'cpu', torch.float32)
        b = _heat_kernel(size, kind, .4, 'cpu', torch.float32)
        full = _heat_kernel(size, kind, .7, 'cpu', torch.float32)
        torch.testing.assert_close(a @ b, full)
    with pytest.raises(ValueError, match='union-vocabulary'):
        graph_corrupt(torch.zeros(1, 250, 26), codec.representation, .5)


def test_refinement_samples_both_branches_and_detaches_prefix(monkeypatch, tmp_path):
    model, codec, trainer, batch = setup('refinement')
    modes, times = [], []

    def probe(*args):
        modes.append(torch.is_grad_enabled())
        times.append(args[2]['v7_noise_time'])
        assert not args[3].requires_grad
        return predict(*args)

    monkeypatch.setattr('dream_robotwin.soft_feedback.runtime.predict_logits', probe)
    for init in (True, False):
        monkeypatch.setattr('dream_robotwin.soft_mask.refinement.sample_training_state',
                            lambda *args: (init, .63))
        modes.clear()
        times.clear()
        loss, metrics = run_forward(model, codec, batch, 'cpu')
        assert metrics['model_calls'] == (1 if init else 10)
        assert modes == ([True] if init else [False] * 9 + [True])
        assert times[-1] == pytest.approx(1 if init else .37)
        assert trainer.model.actions is None
        loss.backward()
        assert torch.isfinite(model.output.weight.grad).all()
        trainer.create_optimizer().step()
        trainer.optimizer.zero_grad(set_to_none=True)
    # Apply kernels BEFORE field-to-union projection.  The union columns are
    # ordered by token id, not by physical adjacency.
    adapter = trainer.model
    adapter.set_batch(batch)
    previous, _ = clean_probabilities(codec.representation, batch['actions'])
    features = state_features(adapter, previous, 9, 10, .63)[:, 1:]
    q = graph_corrupt(previous, codec.representation, .37)
    mask = adapter.embedding.weight[adapter.compact_mask_id]
    expected = .37 * mask + .63 * (adapter.compact_probabilities(q) @ adapter.embedding.weight)
    torch.testing.assert_close(features, expected)
    assert feedback_lambda(codec.config, 9, 10, .63) == pytest.approx(.63)
    save_metadata(codec.config, codec.tokenizer, tmp_path, official_trainer=trainer)
    restored = load_codec(codec.tokenizer, tmp_path)
    assert restored.metadata()['format_version'] == 11
    assert restored.tape.metadata()['noise_condition']


def test_denoising_one_forward_at_three_times_and_roundtrip(monkeypatch, tmp_path):
    model, codec, trainer, batch = setup('denoising')
    modes = []

    def probe(*args):
        modes.append(torch.is_grad_enabled())
        assert 0 <= args[2]['v7_noise_time'] <= 1
        return predict(*args)

    monkeypatch.setattr('dream_robotwin.soft_feedback.runtime.predict_logits', probe)
    for t in (1., .63, 0.):
        loss, metrics = denoising_forward(model, codec, batch, 'cpu', noise_t=t)
        assert metrics['model_calls'] == 1
        assert metrics['noise_t'] == pytest.approx(t)
        assert modes.pop() is True
        loss.backward()
        assert torch.isfinite(model.output.weight.grad).all()
        trainer.create_optimizer().step()
        trainer.optimizer.zero_grad(set_to_none=True)
    for calls in (1, 10, 20):
        trainer.model.set_batch(batch)
        trace = []
        output = trajectory(trainer.model, calls, trace=trace)
        assert trainer.model.calls == calls
        assert len(trace) == calls
        assert output.field_logits.shape == (1, 250, 10)
    save_metadata(codec.config, codec.tokenizer, tmp_path, official_trainer=trainer)
    assert load_codec(codec.tokenizer, tmp_path).metadata()['format_version'] == 12


@pytest.mark.parametrize(('kind', 'protocol', 'format_version'), [
    ('fullmask', V7_TWO_FORWARD_FULLMASK_PROTOCOL, 15),
    ('expert_init', V7_TWO_FORWARD_EXPERT_PROTOCOL, 16),
])
def test_v7_two_forward_uses_graph_noise_and_noise_conditioning(monkeypatch, tmp_path, kind, protocol,
                                                               format_version):
    method = load_test_method(ROOT / f'configs/methods/ssd_vla_2forward_{kind}.yaml')
    codec = SoftFeedbackTokenizer(ToyTokenizer(), method)
    assert codec.config['protocol'] == protocol
    assert codec.config['refinement']['calls'] == 2
    model = TinyVLA()
    trainer = create_trainer_or_skip(model, codec, None)
    actions = torch.zeros(1, 25, 14)
    actions[..., 0] = .001
    batch = dict(input_ids=torch.ones(1, 3, dtype=torch.long), actions=actions)
    modes, times, features = [], [], []

    def probe(vla, active_codec, active_batch, inputs, device, projector):
        modes.append(torch.is_grad_enabled())
        times.append(active_batch['v7_noise_time'])
        features.append(inputs.detach().clone())
        return predict(vla, active_codec, active_batch, inputs, device, projector)

    monkeypatch.setattr('dream_robotwin.soft_feedback.runtime.predict_logits', probe)
    loss, metrics = run_forward(model, codec, batch, 'cpu', target_t=.63)
    assert metrics['model_calls'] == 2
    assert metrics['graph_tau'] == pytest.approx(.63)
    assert modes == [False, True]
    assert times == ([1.0, .63] if kind == 'fullmask' else [.63, .63])
    assert torch.isfinite(loss)
    mask = trainer.model.embedding.weight[trainer.model.compact_mask_id]
    if kind == 'fullmask':
        torch.testing.assert_close(features[0], mask.expand_as(features[0]))
    else:
        assert not torch.allclose(features[0], mask.expand_as(features[0]))
    first_probs = predict(model, codec, trainer.model.batch, features[0], torch.device('cpu'), None).float().softmax(-1)
    corrupted = graph_corrupt(first_probs, codec.representation, .63)
    compact = trainer.model.compact_probabilities(corrupted)
    expected = .63 * mask + .37 * (compact @ trainer.model.embedding.weight)
    torch.testing.assert_close(features[1], expected)
    loss.backward()
    assert torch.isfinite(model.output.weight.grad).all()
    assert trainer.model.actions is None
    trainer.create_optimizer()
    save_metadata(codec.config, codec.tokenizer, tmp_path, official_trainer=trainer)
    assert load_codec(codec.tokenizer, tmp_path).metadata()['format_version'] == format_version


def test_production_time_slot_injection_preserves_action_logits():
    from dream_robotwin.soft_feedback.runtime import predict_logits

    _, codec, _, _ = setup('refinement')

    class Model(TinyVLA):
        def forward(self, **kwargs):
            self.seen = kwargs
            return SimpleNamespace(logits=torch.zeros(1, 250, len(codec.tape.union)))

    model = Model()
    ids, positions = codec.tape.append([2, 3])
    batch = dict(input_ids=ids[None], action_positions=positions[None], attention_mask=torch.ones_like(ids)[None],
                 proprio=torch.zeros(1, 14), pixel_values=torch.zeros(1, 3), image_grid_thw=torch.zeros(3, 3),
                 v7_noise_time=.37)
    features = torch.rand(1, 250, 8)
    logits = predict_logits(model, codec, batch, features, torch.device('cpu'))
    assert logits.shape == (1, 250, 10)
    assert model.seen['all_actions_mask'].sum() == 251
    assert model.seen['noisy_action_features'].shape == (1, 251, 8)
    time = noise_time_features(codec, model.embed, .37, batch_size=1, device='cpu')
    torch.testing.assert_close(model.seen['noisy_action_features'][:, :1], time)
    torch.testing.assert_close(model.seen['noisy_action_features'][:, 1:], features)


def ddp_worker(rank, rendezvous):
    torch.set_num_threads(1)
    torch.distributed.init_process_group('gloo', rank=rank, world_size=2, init_method=f'file://{rendezvous}')
    try:
        import dream_robotwin.soft_feedback.runtime as runtime
        runtime.predict_logits = predict
        for kind in ('refinement', 'denoising'):
            _, codec, _, batch = setup(kind)
            torch.manual_seed(42 + rank)
            model = torch.nn.parallel.DistributedDataParallel(TinyVLA())
            trainer = create_trainer_or_skip(model, codec, None)
            for _ in range(3):
                loss, metrics = run_forward(model, codec, batch, 'cpu')
                loss.backward()
                trainer.create_optimizer().step()
                trainer.optimizer.zero_grad(set_to_none=True)
                values = torch.cat((torch.tensor([metrics['noise_t'], metrics['model_calls']]),
                                    model.module.output.weight.detach().flatten()))
                gathered = [torch.empty_like(values) for _ in range(2)]
                torch.distributed.all_gather(gathered, values)
                torch.testing.assert_close(gathered[0], gathered[1], rtol=0, atol=0)
    finally:
        torch.distributed.destroy_process_group()


def test_ddp_noise_forward_counts_and_updates_agree(tmp_path):
    get_create_trainer_or_skip()
    torch.multiprocessing.spawn(ddp_worker, args=(str(tmp_path / 'ddp'),), nprocs=2, join=True)


def test_official_outer_trainer_recognizes_v7_optimizer_and_validation_path():
    import ast
    backend = ROOT.parent / 'external/Dream-VLX-Native/vla/vla-scripts/finetune_dream.py'
    if not backend.is_file():
        pytest.skip("Dream-VLX backend source is not included in this repository")
    if not backend.is_file():
        pytest.skip("Dream-VLX backend source is not included in this repository")
    tree = ast.parse(backend.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'finetune')
    names = {'official_softmask', 'refinement_softmask', 'denoising_v6', 'v7'}
    assignments = [n for n in function.body if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id in names for t in n.targets)]
    code = compile(ast.Module(body=assignments, type_ignores=[]), str(backend), 'exec')
    for protocol, denoising in (('v7_refinement', False), ('v7_denoising', True)):
        namespace = dict(cfg=SimpleNamespace(soft_feedback_config=True), soft_feedback_method={'protocol': protocol})
        exec(code, namespace)
        assert namespace['official_softmask'] is True  # RefinementTrainer AdamW, weight_decay=0
        assert namespace['refinement_softmask'] is True  # Fixed validation after native saves
        assert namespace['v7'] is True
        assert namespace['denoising_v6'] is denoising
