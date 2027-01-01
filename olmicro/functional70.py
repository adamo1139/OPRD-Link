"""All-layer sampled-vocabulary functional state/delta distillation."""

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def project(model, hidden, ids):
    hidden = model.model.norm(hidden)
    logits = F.linear(
        hidden,
        model.lm_head.weight[ids],
        model.lm_head.bias[ids] if model.lm_head.bias is not None else None,
    )
    return F.log_softmax(logits.float(), dim=-1)


def capture(model, tokens, start, ids, with_grad):
    states = []

    def hook(_module, _args, output):
        x = output[:, start:]
        if with_grad:
            y = checkpoint(lambda z: project(model, z, ids), x, use_reentrant=False)
        else:
            y = project(model, x, ids)
        states.append(y)

    handles = [model.model.embed_tokens.register_forward_hook(hook)]
    handles += [layer.register_forward_hook(hook) for layer in model.model.layers]
    try:
        model.model(tokens, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    if len(states) != len(model.model.layers) + 1:
        raise RuntimeError("Missing or repeated transformer states")
    return states


def loss_for_states(student, teacher, mask, mode):
    if len(student) != len(teacher) or len(student) < 2:
        raise ValueError("D70 requires a matched layer mapping")
    per_layer = []
    weights = mask.float()
    weights = weights / weights.sum(1, keepdim=True).clamp_min(1)
    for i in range(1, len(student)):
        s, t = student[i], teacher[i].detach()
        if mode == "delta":
            s, t = s - student[i - 1], t - teacher[i - 1].detach()
        elif mode != "state":
            raise ValueError("Unknown functional loss")
        # Remove vocabulary-independent offsets; normalize by the detached teacher
        # token RMS to avoid layers with naturally large logits dominating.
        s = s - s.mean(-1, keepdim=True)
        t = t - t.mean(-1, keepdim=True)
        scale = t.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-3)
        err = F.smooth_l1_loss(s / scale, t / scale, reduction="none").mean(-1)
        per_layer.append((err * weights).sum(1).mean())
    return torch.stack(per_layer).mean()


class Objective(torch.nn.Module):
    def __init__(self, student, mode):
        super().__init__()
        self.student, self.mode = student, mode

    def forward(self, tokens, mask, targets, ids):
        states = capture(
            self.student, tokens, tokens.shape[1] - mask.shape[1], ids, True
        )
        return loss_for_states(states, targets, mask, self.mode)
