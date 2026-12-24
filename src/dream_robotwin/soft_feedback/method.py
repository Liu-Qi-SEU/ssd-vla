"""Self-conditioning: no expert inputs, no unrolled gradient, no hidden readout call."""
import torch
import torch.distributed as dist


def training_calls(config, device):
    if config["feedback"] == "direct":
        return 1
    # Use a matching CPU RNG stream for H/S. Broadcast also keeps DDP forward
    # counts identical when rank-specific RNG states/data cursors differ.
    calls = torch.randint(1, config["max_training_calls"] + 1, ()).to(device)
    if dist.is_available() and dist.is_initialized():
        dist.broadcast(calls, src=0)
    return int(calls)


def feedback_embeddings(probabilities, embedding, tape, kind, strength=0.5):
    p = probabilities.detach().float()
    mask = embedding(torch.tensor(tape.mask_id, device=p.device)).detach()
    result = mask.expand(p.shape[0], p.shape[1], -1).clone()
    if strength == 0:
        return result
    for field, size, slots in tape.representation.groups(p.device):
        candidates = embedding(tape.field_ids[field].to(p.device)).detach()
        if kind == "hard":
            predicted = candidates[p[:, slots, :size].argmax(-1)]
        elif kind == "soft":
            # The candidate set is tiny; no full-vocabulary one-hot allocation.
            predicted = (p[:, slots, :size] @ candidates.float()).to(mask.dtype)
        else:
            raise ValueError(f"Unknown feedback kind: {kind}")
        result[:, slots] = (1 - strength) * mask + strength * predicted
    return result.detach()


def iterate(predict, embedding, tape, config, calls, *, training=False, trace=None):
    if calls < 1 or calls > 8 or (config["feedback"] == "direct" and calls != 1):
        raise ValueError("D uses K=1; H/S support K=1..8 (K>4 is diagnostic)")
    features = None
    for index in range(calls):
        with torch.set_grad_enabled(training and index == calls - 1):
            logits = predict(features)
        probabilities = logits.detach().float().softmax(-1)
        if trace is not None:
            trace.append(probabilities.cpu())
        if index + 1 < calls:
            with torch.no_grad():
                features = feedback_embeddings(probabilities, embedding, tape, config["feedback"],
                                               config["feedback_lambda"])
    return logits
