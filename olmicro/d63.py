"""Global Channels/Cross gradient balance for D63-A."""

import torch
import torch.distributed as dist

MAX_WEIGHT = 100.0


def balanced(terms, params, masters, valid, share):
    """Reduce both gradient fields over the same tokens before computing their norms."""
    if not 0 < share < 1:
        raise ValueError("Cross share must be strictly between zero and one")
    ch, cross = terms
    count = valid.sum().float()
    world = dist.get_world_size() if dist.is_initialized() else 1
    if world > 1:
        dist.all_reduce(count)
    if count.item() <= 0:
        raise ValueError("No valid responses")
    size = sum(p.numel() for p in params)

    def gradient(term, retain):
        grads = torch.autograd.grad(
            term * (world / count), params, retain_graph=retain, allow_unused=True
        )
        flat = count.new_zeros(size)
        offset = 0
        for p, g in zip(params, grads, strict=True):
            if g is not None:
                flat[offset : offset + p.numel()].copy_(g.reshape(-1))
            offset += p.numel()
        if world > 1:
            for chunk in flat.split(2**24):
                dist.all_reduce(chunk)
            flat.div_(world)
        return flat, [g is not None for g in grads]

    a, left = gradient(ch, True)
    b, right = gradient(cross, False)
    if not all(x or y for x, y in zip(left, right, strict=True)):
        raise RuntimeError("Student parameter disconnected from both D63 losses")
    cn, xn = a.norm(), b.norm()
    if not (torch.isfinite(cn + xn) & (cn > 0) & (xn > 0)).item():
        raise FloatingPointError("Invalid D63 gradient norm")
    cosine = a.dot(b) / (cn * xn)
    raw = (share / (1 - share)) * cn / xn
    weight = raw.clamp(max=MAX_WEIGHT)
    achieved = weight * xn / (cn + weight * xn)
    a.add_(b.mul_(weight))
    offset = 0
    for p, m in zip(params, masters, strict=True):
        m.grad = a[offset : offset + p.numel()].view_as(m)
        offset += p.numel()
    info = dict(
        link_loss=ch.detach() * world / count,
        cross_relative_mse=cross.detach() * world / count,
        response_tokens=count,
        channels_grad_norm=cn,
        cross_grad_norm=xn,
        cross_weight=weight,
        grad_share_cross=achieved,
        grad_cosine=cosine,
        cross_capped=(raw > MAX_WEIGHT).float(),
    )
    return info["link_loss"] + weight * info["cross_relative_mse"], info
