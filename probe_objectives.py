"""Losses and backward boundaries for D12–D15."""

from contextlib import ExitStack
import torch
import torch.nn.functional as F
from features import blocks
from relational import trajectory, target
from probe_components import device
from probe_v03 import logits, tokens
from probe_link import kl
from opd_loss import surrogate

GRAMS = ("gram", "centered", "sqrt", "quarter", "simkl", "cka")
WINDOWS = ("raw", "pool0", "conditional", "attention", "ffn")


class Spectral(torch.autograd.Function):
    @staticmethod
    def forward(ctx, g, gamma):
        lam, u = torch.linalg.eigh((g + g.mT) * 0.5)
        lam = lam.clamp_min(0) + 1e-4
        v = lam.pow(gamma)
        a, b = lam.unsqueeze(-1), lam.unsqueeze(-2)
        close = (a - b).abs() < 1e-3 * (a + b)
        d = torch.where(
            close,
            gamma * ((a + b) / 2).pow(gamma - 1),
            (v.unsqueeze(-1) - v.unsqueeze(-2)) / (a - b),
        )
        ctx.save_for_backward(u, d)
        return (u * v.unsqueeze(-2)) @ u.mT

    @staticmethod
    def backward(ctx, grad):
        u, d = ctx.saved_tensors
        return u @ (d * (u.mT @ ((grad + grad.mT) * 0.5) @ u)) @ u.mT, None


def grams(h, names):
    z = F.normalize(h, dim=-1)
    g = z @ z.mT
    c = g - g.mean(-1, True)
    c = c - c.mean(-2, True)
    n = g.size(-1)
    out = {}
    for name in names:
        if name == "gram":
            y = g
        elif name == "centered":
            y = c
        elif name == "cka":
            y = F.normalize(c.flatten(1), dim=1, eps=1e-6)
        elif name == "simkl":
            mask = ~torch.eye(n, dtype=torch.bool, device=h.device)
            y = (g[:, mask].reshape(len(g), n, n - 1) / 0.1).log_softmax(-1)
        else:
            y = Spectral.apply(c / n, {"sqrt": 0.5, "quarter": 0.25}[name])
        out[name] = y
    return out


def detach_input(module, args, kwargs):
    if args:
        return (args[0].detach(), *args[1:]), kwargs
    return args, dict(kwargs, hidden_states=kwargs["hidden_states"].detach())


def forward(model, r, w=0):
    with ExitStack() as stack:
        if w:
            for layer in blocks(model)[w::w]:
                stack.callback(
                    layer.register_forward_pre_hook(
                        detach_input, with_kwargs=True
                    ).remove
                )
        return trajectory(model, r, device(model))


def anchored(x, ref, r, w):
    raw, c = ref.center(x, tokens(r))
    k = F.normalize(c, dim=-1) @ ref.anchors[1]
    incoming = k[:-1:2]
    if w:
        boundary = torch.arange(len(incoming), device=x.device) % w == 0
        incoming = torch.where(boundary[:, None, None], incoming.detach(), incoming)
    return dict(
        raw=F.normalize(raw[2::2], dim=-1) @ ref.anchors[0][2::2],
        conditional=k[2::2],
        pool0=F.normalize(c[2::2].mean(1, True), dim=-1) @ ref.anchors[1][2::2],
        attention=k[1::2] - incoming,
        ffn=k[2::2] - k[1::2],
    )


@torch.no_grad()
def teacher_data(models, refs, vocabs, r, edges, names):
    s, t = models
    x, h = forward(t, r)
    data = {}
    if set(names) & set(WINDOWS):
        for k, y in anchored(x, refs[1], r, 0).items():
            if k in names:
                data[k] = target(y.flatten(1), edges[k], k in ("attention", "ffn"))
    gs = [k for k in GRAMS if k in names]
    if gs:
        data.update(grams(x[2::2][[b - 1 for b in edges["raw"][1:]]], gs))
    if set(names) & {"power", "top16", "forward_kl", "nll"}:
        data["p"] = logits(t, h, r, vocabs[1])
    return {k: v.to(device(s)) for k, v in data.items()}


def losses(s, ref, vocab, r, data, names, w=0):
    x, h = forward(s, r, w)
    n = len(tokens(r))
    out = {}
    if set(names) & set(WINDOWS):
        for k, y in anchored(x, ref, r, w).items():
            if k in names:
                out[k] = n * F.mse_loss(y.flatten(1), data[k])
    gs = [k for k in GRAMS if k in names]
    if gs:
        for k, y in grams(x[2::2], gs).items():
            t = data[k]
            if n < 2:
                v = y.sum() * 0
            elif k == "simkl":
                v = kl(t, y).mean()
            elif k == "cka":
                v = (t - y).square().sum(1).mean() / 2
            else:
                v = F.mse_loss(y, t)
            out[k] = n * v
    if set(names) & {"power", "top16", "forward_kl", "nll"}:
        if w:
            raise ValueError("Output gradients require global backward")
        p = data["p"]
        q = logits(s, h, r, vocab)
        labels = torch.tensor(tokens(r), device=q.device)
        ids = torch.searchsorted(vocab, labels)
        if not torch.equal(vocab[ids], labels):
            raise ValueError("Token outside shared vocabulary")
        lp = q.gather(1, ids[:, None]).flatten()
        if "power" in names:
            out["power"] = surrogate(
                lp, lp.detach(), p.gather(1, ids[:, None]).flatten(), "power", 10
            )
        if "top16" in names:
            top, idx = q.topk(16)
            out["top16"] = kl(
                top.log_softmax(-1), p.gather(1, idx).log_softmax(-1)
            ).sum()
        if "forward_kl" in names:
            out["forward_kl"] = kl(p, q).sum()
        if "nll" in names:
            out["nll"] = -lp.sum()
    return {k: out[k] for k in names}
