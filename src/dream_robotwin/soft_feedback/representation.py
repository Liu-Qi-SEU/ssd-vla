"""One physical decoder and loss shared by D/H/S; magnitude has no CE target."""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

FIELD_TOKENS = (
    ("right", "left", "forward", "backward", "up", "down", "still"),
    tuple(str(i) for i in range(10)),
    ("X", "x", "Y", "y", "Z", "z", "still"),
    tuple(str(i) for i in range(10)),
    ("closed", "open"),
)
FIELD_SIZES = tuple(map(len, FIELD_TOKENS))


@dataclass(frozen=True)
class ActionRepresentation:
    translation_radius: float
    rotation_radius: float
    horizon: int = 25
    epsilon: float = 1e-6
    translation_still_threshold_m: float = 3.129063829155309e-7
    rotation_still_threshold_rad: float = 8.185457012912891e-7
    action_contract_id: str | None = None

    def __post_init__(self):
        if self.horizon != 25 or any(not 0 < x < float("inf") for x in (
            self.translation_radius, self.rotation_radius, self.epsilon
        )) or any(not 0 <= x < float("inf") for x in (
            self.translation_still_threshold_m, self.rotation_still_threshold_rad
        )):
            raise ValueError("Expected H=25, finite positive radii/epsilon, and finite nonnegative physical deadzones")

    @property
    def slots(self):
        return self.horizon * 10

    def groups(self, device=None):
        fields = torch.arange(self.slots, device=device) % 5
        return [(field, size, fields == field) for field, size in enumerate(FIELD_SIZES)]

    def canonicalize_actions(self, actions):
        """Remove train-calibrated no-motion residue while preserving grippers."""
        actions = actions.float()
        if actions.shape[-2:] != (self.horizon, 14) or not torch.isfinite(actions).all():
            raise ValueError("Expected finite physical actions [...,25,14]")
        arms = actions.reshape(*actions.shape[:-1], 2, 7).clone()
        for start, threshold in (
            (0, self.translation_still_threshold_m),
            (3, self.rotation_still_threshold_rad),
        ):
            vector = arms[..., start:start + 3]
            moving = torch.linalg.vector_norm(vector, dim=-1, keepdim=True) > threshold
            arms[..., start:start + 3] = torch.where(moving, vector, torch.zeros_like(vector))
        return arms.reshape_as(actions)

    def targets(self, actions, *, check_bounds=True):
        actions = self.canonicalize_actions(actions)
        arms = actions.reshape(*actions.shape[:-1], 2, 7)
        weights = actions.new_zeros(*arms.shape[:-1], 5, 10)
        magnitudes = []
        for field, start, radius in ((0, 0, self.translation_radius), (2, 3, self.rotation_radius)):
            vector = arms[..., start:start + 3]
            l1 = vector.abs().sum(-1, keepdim=True)
            denominator = torch.where(l1 > 0, l1, torch.ones_like(l1))
            weights[..., field, :6:2] = vector.clamp_min(0) / denominator
            weights[..., field, 1:6:2] = (-vector).clamp_min(0) / denominator
            weights[..., field, 6] = (l1 == 0).squeeze(-1)
            magnitudes.append(torch.linalg.vector_norm(vector, dim=-1) / radius)
        magnitude = torch.stack(magnitudes, -1)
        if check_bounds and (magnitude > 1 + 2e-6).any():
            raise ValueError("Training motion exceeds train-only radius")
        gripper = arms[..., 6]
        if ((gripper < -1e-6) | (gripper > 1 + 1e-6)).any():
            raise ValueError("Absolute gripper must lie in [0,1]")
        weights[..., 4, 1] = gripper.clamp(0, 1)
        weights[..., 4, 0] = 1 - weights[..., 4, 1]
        # Magnitude entries are deliberately zero: there is NO categorical target.
        return weights.reshape(*actions.shape[:-2], self.slots, 10), magnitude

    def decode(self, probabilities):
        p = probabilities.float()  # Readout and losses stay FP32 even under BF16 autocast.
        weights = p.reshape(*p.shape[:-2], self.horizon, 2, 5, 10)
        anchors = torch.arange(10, device=p.device, dtype=torch.float32) / 9
        output = p.new_zeros(*weights.shape[:-2], 7)
        for direction, magnitude, start, radius in (
            (0, 1, 0, self.translation_radius), (2, 3, 3, self.rotation_radius)
        ):
            b = weights[..., direction, :6:2] - weights[..., direction, 1:6:2]
            mass = b.abs().sum(-1, keepdim=True)
            norm = torch.linalg.vector_norm(b, dim=-1, keepdim=True)
            rho = (weights[..., magnitude, :] * anchors).sum(-1, keepdim=True) * radius
            output[..., start:start + 3] = rho * mass * b / norm.clamp_min(self.epsilon)
        output[..., 6] = weights[..., 4, 1]
        return self.canonicalize_actions(output.reshape(*p.shape[:-2], self.horizon, 14))

    def loss(self, logits, actions, *, locality_weight=0.1, action_loss_weight=1.0,
             check_bounds=True):
        if not torch.isfinite(torch.as_tensor(action_loss_weight)) or float(action_loss_weight) < 0:
            raise ValueError("action_loss_weight must be finite and nonnegative")
        actions = self.canonicalize_actions(actions)
        targets, target_magnitude = self.targets(actions, check_bounds=check_bounds)
        p = logits.float().softmax(-1)
        ce = []
        for field, size, selected in self.groups(logits.device):
            if field in (0, 2, 4):
                ce.append(-(targets[..., selected, :size] * F.log_softmax(
                    logits[..., selected, :size].float(), -1
                )).sum(-1).mean())
        soft_ce = torch.stack(ce).mean()  # Equal weighting of the three supervised fields.
        shaped = p.reshape(*p.shape[:-2], self.horizon, 2, 5, 10)
        mag_p = shaped[..., [1, 3], :]
        anchors = torch.arange(10, device=p.device, dtype=torch.float32) / 9
        mean = (mag_p * anchors).sum(-1)
        magnitude_mse = (mean - target_magnitude).square().mean()
        distance = (anchors - target_magnitude[..., None]).abs()
        locality = (mag_p * F.relu(distance - 1 / 9).square()).sum(-1).mean()
        decoded = self.decode(p)
        scales = p.new_tensor(([self.translation_radius] * 3 + [self.rotation_radius] * 3 + [1.]) * 2)
        action_mse = ((decoded - actions) / scales).square().mean()
        loss = soft_ce + magnitude_mse + locality_weight * locality + float(action_loss_weight) * action_mse
        metrics = {
            "loss_value": loss.detach(), "soft_ce": soft_ce.detach(),
            "direction_ce": torch.stack(ce[:2]).mean().detach(), "gripper_ce": ce[2].detach(),
            "magnitude_mse": magnitude_mse.detach(), "magnitude_locality": locality.detach(),
            "action_mse": action_mse.detach(), "magnitude_mae": (mean - target_magnitude).abs().mean().detach(),
            "out_of_radius_rate": (target_magnitude > 1 + 2e-6).float().mean().detach(),
            "action_loss_weight": float(action_loss_weight),
        }
        return loss, {key: float(value) for key, value in metrics.items()}
