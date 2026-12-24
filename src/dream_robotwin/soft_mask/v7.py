"""Physical graph corruption used by the V7 method candidates."""

from __future__ import annotations

import math

import torch


def _heat_kernel(size: int, kind: str, tau: float, device, dtype):
    if tau <= 0:
        return torch.eye(size, device=device, dtype=dtype)
    adjacency = torch.zeros((size, size), device=device, dtype=dtype)
    if size == 10:
        index = torch.arange(9, device=device)
        adjacency[index, index + 1] = 1
        adjacency[index + 1, index] = 1
    elif size == 7 and kind in {"translation", "rotation"}:
        vectors = torch.tensor(
            [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1], [0, 0, 0]],
            device=device, dtype=dtype,
        )
        distance = torch.cdist(vectors, vectors).square()
        adjacency[:6, :6] = torch.exp(-distance[:6, :6] / 2).masked_fill(
            torch.eye(6, device=device, dtype=torch.bool), 0
        )
    else:
        return torch.eye(size, device=device, dtype=dtype)
    degree = adjacency.sum(-1)
    laplacian = torch.diag(degree) - adjacency
    return torch.matrix_exp(-float(tau) * laplacian)


def graph_corrupt(probabilities, representation, tau: float):
    """Diffuse each field distribution by its physical graph heat kernel."""
    if probabilities.ndim != 3 or probabilities.shape[-2:] != (250, 10):
        raise ValueError('Graph corruption expects padded field probabilities [B,250,10], not union-vocabulary columns')
    if tau <= 0:
        return probabilities
    result = probabilities.clone()
    kernels = {
        0: _heat_kernel(7, "translation", tau, probabilities.device, probabilities.dtype),
        1: _heat_kernel(10, "magnitude", tau, probabilities.device, probabilities.dtype),
        2: _heat_kernel(7, "rotation", tau, probabilities.device, probabilities.dtype),
        3: _heat_kernel(10, "magnitude", tau, probabilities.device, probabilities.dtype),
        4: torch.eye(2, device=probabilities.device, dtype=probabilities.dtype),
    }
    for field, size, selected in representation.groups(probabilities.device):
        values = probabilities[:, selected, :size]
        result[:, selected, :size] = values @ kernels[field][:size, :size]
    return result


def heat_time(config) -> float:
    value = config.get("refinement", {}).get("heat_time", 1.0)
    if not math.isfinite(float(value)) or float(value) < 0:
        raise ValueError("V7 heat_time must be finite and nonnegative")
    return float(value)


def noise_time_features(codec, embedding, noise_t, *, batch_size, device):
    """Expose continuous t using one native digit-embedding interpolation."""
    t = float(noise_t)
    if not math.isfinite(t) or not 0 <= t <= 1:
        raise ValueError('Explicit noise time must be finite and in [0,1]')
    x = 9 * t
    low = min(int(x), 9)
    high = min(low + 1, 9)
    fraction = x - low
    candidates = embedding(codec.tape.field_ids[1].to(device)).detach()
    result = (1 - fraction) * candidates[low] + fraction * candidates[high]
    return result[None, None].expand(batch_size, 1, -1)
