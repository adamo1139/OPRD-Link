"""Flex-KD equations 1–7, generation recipe (Appendix B.2), on fixed prefixes."""

import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint


def hidden(model, windows):
    ids = windows[:, :-1].contiguous()
    return model.model(ids, use_cache=False).last_hidden_state.flatten(0, 1)


def rank_features(teacher, windows, width):
    # Score the observed next token's log probability. Only differentiate the
    # readout wrt its input. Teacher parameters and backbone stay frozen.
    scores = torch.zeros(teacher.lm_head.weight.size(1), device=windows.device)
    for window in windows.split(1):
        with torch.no_grad():
            h = hidden(teacher, window)
        for x, y in zip(
            h.split(128), window[:, 1:].reshape(-1).split(128), strict=True
        ):
            z = x.detach().requires_grad_()
            loss = torch.nn.functional.cross_entropy(
                teacher.lm_head(z).float(), y, reduction="sum"
            )
            (grad,) = torch.autograd.grad(loss, z)
            scores.add_(grad.float().abs().sum(0))
    dist.all_reduce(scores)
    scores.div_(windows.size(0) * dist.get_world_size() * (windows.size(1) - 1))
    if width > scores.numel() or not torch.isfinite(scores).all() or scores.max() <= 0:
        raise ValueError("Invalid teacher feature ranking")
    return scores.argsort(descending=True, stable=True)[:width], scores


def feature_loss(s, t, world):
    # Eq. 5 uses uncentered correlations over observations, not hidden axes.
    s, t = s.float(), t.detach().float()
    local = torch.stack([(s * t).sum(0), s.square().sum(0), t.square().sum(0)])
    if world > 1:
        total = local.detach().clone()
        dist.all_reduce(total)
        # Exact global value. Compensate for DDP averaging local derivatives.
        local = total + (local - local.detach()) * world
    dot, ss, tt = local.unbind()
    corr = dot / (ss * tt).clamp_min(1e-24).sqrt()
    return (1 - corr).square().sum()


def reverse_kl(student_head, teacher_head, s, t):
    log_s = student_head(s).float().log_softmax(-1)
    with torch.no_grad():
        log_t = teacher_head(t).float().log_softmax(-1)
    return (log_s.exp() * (log_s - log_t)).sum()


class FlexKD(torch.nn.Module):
    def __init__(self, student):
        super().__init__()
        self.student = student

    def forward(self, windows, teacher, order):
        with torch.no_grad():
            t = hidden(teacher, windows)
        s = hidden(self.student, windows)
        flex = feature_loss(s, t.index_select(1, order), dist.get_world_size())
        # Keep the native teacher feature order for the language head.
        kl = sum(
            checkpoint(
                reverse_kl,
                self.student.lm_head,
                teacher.lm_head,
                x,
                y,
                use_reentrant=False,
                preserve_rng_state=False,
            )
            for x, y in zip(s.split(128), t.split(128), strict=True)
        ) / len(s)
        return flex, kl
