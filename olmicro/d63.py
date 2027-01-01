"""Global Channels/Cross gradient balance for D63."""

import torch
import torch.distributed as dist

MAX_WEIGHT = 100.0


def balanced(terms, params, masters, valid, share, *, project=False):
    return balanced_chunks(
        iter([terms]), params, masters, valid, share, project=project
    )


def balanced_chunks(chunks, params, masters, valid, share, *, project=False):
    """Accumulate raw gradients before global normalization and balancing."""
    if not 0 < share <= 1 or (project and share == 1):
        raise ValueError("Invalid Cross share or projection mode")
    count = valid.sum().float()
    world = dist.get_world_size() if dist.is_initialized() else 1
    if world > 1:
        dist.all_reduce(count)
    if count.item() <= 0:
        raise ValueError("No valid responses")
    size = sum(p.numel() for p in params)
    a = count.new_zeros(size)
    b = count.new_zeros(size) if share < 1 else None
    ch = count.new_zeros(())
    cross = count.new_zeros(())
    used = [False] * len(params)
    for left, right in chunks:
        ch += left.detach()
        cross += right.detach()
        parts = (
            ((left, a, True), (right, b, False)) if share < 1 else ((right, a, False),)
        )
        for loss, dst, retain in parts:
            grads = torch.autograd.grad(
                loss, params, retain_graph=retain, allow_unused=True
            )
            offset = 0
            for i, (p, g) in enumerate(zip(params, grads, strict=True)):
                if g is not None:
                    dst[offset : offset + p.numel()].add_(g.reshape(-1))
                    used[i] = True
                offset += p.numel()
            del grads
    if not all(used):
        raise RuntimeError("Student parameter disconnected from both D63 losses")
    for buf in (a, b):
        if buf is not None:
            if world > 1:
                for chunk in buf.split(2**24):
                    dist.all_reduce(chunk)
            buf.div_(count)
    diagnostics = {}
    if share == 1:
        xn = a.norm()
        cn = raw = count.new_zeros(())
        achieved = weight = count.new_ones(())
    else:
        cn, xn = a.norm(), b.norm()
        dot = a.dot(b)
        diagnostics["grad_cosine"] = dot / (cn * xn)
        raw = (share / (1 - share)) * cn / xn
        weight = raw.clamp(max=MAX_WEIGHT)
        effective = cn
        if project:
            a.addcmul_(b, -dot.clamp_max(0) / xn.square())
            effective = a.norm()
            diagnostics.update(
                projected_channels_norm=effective, projection_active=(dot < 0).float()
            )
        achieved = weight * xn / (effective + weight * xn)
        a.add_(b.mul_(weight))
    if not (torch.isfinite(cn + xn) & (xn > 0) & ((cn > 0) | (share == 1))).item():
        raise FloatingPointError("Invalid D63 gradient norm")
    offset = 0
    for p, m in zip(params, masters, strict=True):
        m.grad = a[offset : offset + p.numel()].view_as(m)
        offset += p.numel()
    info = dict(
        link_loss=ch.detach() * world / count if share < 1 else cn,
        cross_relative_mse=cross.detach() * world / count,
        response_tokens=count,
        channels_grad_norm=cn,
        cross_grad_norm=xn,
        cross_weight=weight,
        grad_share_cross=achieved,
        **diagnostics,
        cross_capped=(raw > MAX_WEIGHT).float(),
    )
    return info["link_loss"] + weight * info["cross_relative_mse"], info
