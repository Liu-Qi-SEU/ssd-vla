"""Geometry, locality and detached self-conditioning are method contracts."""
import pytest
import torch

from dream_robotwin.data.arm_language import correct_arm_language
from dream_robotwin.soft_feedback.method import feedback_embeddings, iterate
from dream_robotwin.soft_feedback.representation import ActionRepresentation
from dream_robotwin.soft_feedback.tokens import FIELD_TOKENS, NativeTape


class ToyTokenizer:
    mask_token_id = 1
    model_max_length = 8192

    def __init__(self):
        words = sorted({word for words in FIELD_TOKENS for word in words})
        self.ids = {word: i + 2 for i, word in enumerate(words)}

    def __len__(self):
        return 100

    def encode(self, text, **kwargs):
        markers = {"\nActions:\n": 51, " ": 52, "\n": 53}
        if text.startswith("Step "):
            return [54]
        if text.startswith(" | Right arm: "):
            return [55]
        if text in markers:
            return [markers[text]]
        return [self.ids.get(text, 50)]


def legal_logits(representation, batch=1):
    logits = torch.full((batch, representation.slots, 10), -torch.inf)
    for _, size, slots in representation.groups():
        logits[:, slots, :size] = torch.randn(batch, int(slots.sum()), size)
    return logits.requires_grad_()


def test_expert_reconstruction_without_magnitude_ce_target():
    rep = ActionRepresentation(.03, .2)
    actions = torch.randn(12, 25, 14) * .001
    actions[..., [6, 13]] = torch.rand(12, 25, 2)
    actions[0] = 0
    weights, magnitudes = rep.targets(actions)
    shaped = weights.reshape(12, 25, 2, 5, 10)
    assert shaped[..., [1, 3], :].eq(0).all()
    # A two-anchor distribution is merely one exact readout example, not a loss target.
    for i, field in enumerate((1, 3)):
        coordinate = magnitudes[..., i] * 9
        low = coordinate.floor().long()
        fraction = coordinate - low
        shaped[..., field, :].scatter_add_(-1, low[..., None], (1 - fraction)[..., None])
        shaped[..., field, :].scatter_add_(-1, (low + 1).clamp_max(9)[..., None], fraction[..., None])
    torch.testing.assert_close(rep.decode(weights), rep.canonicalize_actions(actions), atol=1e-8, rtol=1e-5)
    assert shaped[0, :, :, 0, 6].eq(1).all()


@pytest.mark.parametrize("mass,opposite", [(0.002, 0.), (.5, .499999), (0., 0.)])
def test_still_and_cancellation_shrink_motion(mass, opposite):
    rep = ActionRepresentation(1., 1.)
    p = torch.zeros(1, 250, 10)
    p[:, 0::5, 0], p[:, 0::5, 1] = mass, opposite
    p[:, 0::5, 6] = 1 - mass - opposite
    p[:, 1::5, 9] = 1
    output = rep.decode(p)
    assert output[..., 0].abs().max() <= abs(mass - opposite) + 1e-7
    assert torch.isfinite(output).all()


def test_locality_penalizes_far_mass_with_same_correct_mean():
    rep = ActionRepresentation(1., 1.)
    actions = torch.zeros(1, 25, 14)
    actions[..., [0, 3, 7, 10]] = .5
    near, far = (torch.full((1, 250, 10), -torch.inf) for _ in range(2))
    for _, size, slots in rep.groups():
        near[:, slots, :size] = 0
        far[:, slots, :size] = 0
    for field in (1, 3):
        near[:, field::5] = -torch.inf
        far[:, field::5] = -torch.inf
        near[:, field::5, [4, 5]] = 0
        far[:, field::5, [0, 9]] = 0
    _, near_metrics = rep.loss(near, actions)
    _, far_metrics = rep.loss(far, actions)
    assert near_metrics["magnitude_mse"] == pytest.approx(0, abs=1e-12)
    assert far_metrics["magnitude_mse"] == pytest.approx(0, abs=1e-12)
    assert near_metrics["magnitude_locality"] == 0
    assert far_metrics["magnitude_locality"] > .1


def test_gradients_finite_including_exact_cancellation_and_bfloat16_context():
    rep = ActionRepresentation(.03, .2)
    logits = legal_logits(rep)
    actions = torch.zeros(1, 25, 14)
    actions[..., 0] = .001
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, _ = rep.loss(logits, actions)
    loss.backward()
    assert loss.dtype == torch.float32 and torch.isfinite(logits.grad).all()
    assert logits.grad[:, 1::5].abs().sum() > 0
    # A near-still direction must receive a physical gradient through its net mass.
    p = torch.zeros(1, 250, 10)
    p[:, 0::5, 0], p[:, 0::5, 6], p[:, 1::5, 9] = .1, .9, 1
    p.requires_grad_()
    rep.decode(p).square().sum().backward()
    assert p.grad[:, 0::5, 0].abs().sum() > 0


@pytest.mark.parametrize("kind", ["hard", "soft"])
def test_exact_call_count_detached_feedback_and_no_target_input(kind):
    rep = ActionRepresentation(1., 1.)
    tape = NativeTape(ToyTokenizer(), rep)
    embedding = torch.nn.Embedding(100, 8)
    embedding.weight.requires_grad_(False)
    parameter = torch.nn.Parameter(torch.ones(()))
    enabled, feedback = [], []

    def predict(features):
        enabled.append(torch.is_grad_enabled())
        feedback.append(features)
        if features is not None:
            assert not features.requires_grad
        values = legal_logits(rep).detach()
        return torch.where(torch.isfinite(values), values.nan_to_num() * parameter, values)

    logits = iterate(predict, embedding, tape, dict(feedback=kind, feedback_lambda=.5), 4, training=True)
    assert enabled == [False, False, False, True]
    assert feedback[0] is None and all(x is not None for x in feedback[1:])
    logits[torch.isfinite(logits)].sum().backward()
    assert parameter.grad is not None and torch.isfinite(parameter.grad)


def test_embedding_endpoints_and_full_distribution():
    rep = ActionRepresentation(1., 1.)
    tape = NativeTape(ToyTokenizer(), rep)
    embedding = torch.nn.Embedding(100, 8)
    p = torch.zeros(1, 250, 10)
    p[..., 0] = 1
    zero = feedback_embeddings(p, embedding, tape, "soft", 0)
    torch.testing.assert_close(zero, embedding.weight[1].detach().expand_as(zero))
    hard = feedback_embeddings(p, embedding, tape, "hard", 1)
    soft = feedback_embeddings(p, embedding, tape, "soft", 1)
    torch.testing.assert_close(hard, soft)
    p[..., 0], p[..., 1] = .6, .4
    assert not torch.equal(feedback_embeddings(p, embedding, tape, "hard"),
                           feedback_embeddings(p, embedding, tape, "soft"))
    assert not soft.requires_grad


def test_validation_out_of_radius_is_reported_without_target_clipping():
    rep = ActionRepresentation(1., 1.)
    actions = torch.zeros(1, 25, 14)
    actions[..., 0] = 2
    with pytest.raises(ValueError, match="radius"):
        rep.loss(legal_logits(rep), actions)
    _, metrics = rep.loss(legal_logits(rep), actions, check_bounds=False)
    assert metrics["out_of_radius_rate"] == .25


def test_tape_has_250_masks_and_no_schedule_or_mode():
    tape = NativeTape(ToyTokenizer(), ActionRepresentation(1., 1.))
    ids, positions = tape.append([70, 71])
    assert positions.shape == (250,) and ids[positions].eq(1).all()
    assert ids[:2].tolist() == [70, 71]
    assert (ids == 54).sum() == 25
    assert (ids == 55).sum() == 25
    assert tape.metadata()["logits_alignment"] == "action_position_minus_one"


def test_explicit_arm_words_follow_numeric_single_arm_identity():
    rows = [b"Use the RIGHT arm to turn the cap.", b"Keep the left-hand gripper closed.",
            b"Move the bottle to the right of the tray.", b"Use the left arm and right arm together."]
    corrected, changed_frames, changed_terms = correct_arm_language(rows, "left")
    assert corrected == [b"Use the LEFT arm to turn the cap.", b"Keep the left-hand gripper closed.",
                         b"Move the bottle to the right of the tray.",
                         b"Use the left arm and left arm together."]
    assert changed_frames == 2 and changed_terms == 2


def test_physical_numeric_deadzone_is_canonical_still_for_targets_and_decode():
    rep = ActionRepresentation(.03, .18)
    translation_threshold = rep.translation_still_threshold_m
    rotation_threshold = rep.rotation_still_threshold_rad
    actions = torch.zeros(1, 25, 14)
    actions[..., 0] = translation_threshold * .9
    actions[..., 3] = rotation_threshold * 1.1
    actions[..., 6] = .3
    actions[..., 7] = translation_threshold * 1.1
    actions[..., 10] = rotation_threshold * .9
    actions[..., 13] = .7
    canonical = rep.canonicalize_actions(actions)
    assert canonical[..., 0].eq(0).all()
    assert canonical[..., 3].ne(0).all()
    assert canonical[..., 7].ne(0).all()
    assert canonical[..., 10].eq(0).all()
    torch.testing.assert_close(canonical[..., [6, 13]], actions[..., [6, 13]])

    target, magnitude = rep.targets(actions)
    shaped = target.reshape(1, 25, 2, 5, 10)
    assert shaped[..., 0, 0, 6].eq(1).all()
    assert shaped[..., 0, 2, 6].eq(0).all()
    assert magnitude[..., 0, 0].eq(0).all()
    assert magnitude[..., 0, 1].gt(0).all()
    assert magnitude[..., 1, 0].gt(0).all()
    assert magnitude[..., 1, 1].eq(0).all()

    p = torch.zeros(1, 250, 10)
    p[:, 0::5, 0] = 1
    p[:, 1::5, 0] = .55
    p[:, 1::5, 1] = .45
    p[:, 2::5, 6] = 1
    p[:, 3::5, 0] = 1
    p[:, 4::5, 1] = 1
    decoded = rep.decode(p)
    assert decoded[..., 0].gt(translation_threshold).all()

    tiny = p.clone()
    tiny[:, 1::5, 0] = 1 - 1e-6
    tiny[:, 1::5, 1] = 1e-6
    assert rep.decode(tiny)[..., 0].eq(0).all()
