"""Same-coordinate late-checkpoint losses. All use corresponding blocks."""

import torch
import torch.nn.functional as F
import link45
from features import feature
from geometry import project

from night48 import MODES

SIGNALS = ("hidden", "attention", "ffn")


def distance(x, y, perms, channel):
    # Squared normalized difference stays exactly zero on identical vectors,
    # including zero vectors. Keep only the first-order VJP during training.
    def angular(a, b):
        return 0.5 * (
            F.normalize(a, dim=-1, eps=1e-6) - F.normalize(b, dim=-1, eps=1e-6)
        ).square().sum(-1)

    loss = (
        angular(x, y)
        + 0.1 * ((x.norm(dim=-1) + 1e-6).log() - (y.norm(dim=-1) + 1e-6).log()).square()
    )
    for p in perms:
        a, b = [v.index_select(-1, p).unflatten(-1, (-1, channel)) for v in (x, y)]
        loss = loss + angular(a, b).mean(-1) / len(perms)
    return loss.sum()


def geometry(mode, states, aux, ts, ta, left, right, *, audit=False):
    depth = len(states) - 1
    total = states[0].new_zeros((), dtype=torch.float32)
    stats = {}
    if mode == "control":
        return total, stats
    if mode not in MODES:
        raise ValueError(mode)
    for key in ("delta",) if mode == "delta" else SIGNALS:
        value = 0.0
        for i in range(depth):
            x, y = feature(states, i, key, aux), feature(ts, i, key, ta)
            perms = ()
            if mode in ("pca", "channels"):
                x, y = [project(v, right[key], i) for v in (x, y)]
                if mode == "channels":
                    perms = left[key]["perm"][i, i]
            elif mode == "delta":
                perms = (torch.arange(x.size(-1), device=x.device),)
            if x.requires_grad:
                leaf = x.detach().requires_grad_()
                part = distance(leaf, y, perms, left["channel"])
                g = torch.autograd.grad(part, leaf)[0]
                value = value + part.detach() + ((x - x.detach()) * g).sum()
            else:
                value = value + distance(x, y, perms, left["channel"])
        stats[key + "_distance"] = (value if audit else value.detach()) / depth
        total = total + value / depth
    return total / (1 if mode == "delta" else len(SIGNALS)), stats


def prepare(student, root, path, mode, weight, *, d50_a=False):
    from tokenizers import Tokenizer

    device = next(student.parameters()).device
    tok = Tokenizer.from_file(str(root / "teacher/tokenizer.json"))
    special = {i for i, t in tok.get_added_tokens_decoder().items() if t.special}
    vocab = sorted(set(tok.get_vocab().values()) - special)
    left = link45.load_link(path, "student", device, components=True)
    right = link45.load_link(path, "teacher", device, components=True)
    return link45.Link(
        student, left, right, vocab, d48_mode=mode, d48_weight=weight, d50_a=d50_a
    )
