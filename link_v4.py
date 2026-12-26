"""LINK v0.4. Fixed White Conditional coordinates, global gradients and SFT replay."""

import json
import random
from pathlib import Path

import torch

from geometry import file_hash
from link_v3 import project


def terms(pred, target):
    """One value per layer, over valid response tokens of this microbatch."""
    if pred.shape != target.shape or pred.ndim != 3 or not pred.size(1):
        raise ValueError("Invalid LINK v4 projection shape")

    def moments(x):
        x = x.float()
        if x.size(1) > 1:
            x = x - x.mean(1, keepdim=True)
        cov = x.transpose(1, 2) @ x / x.size(1)
        var = cov.diagonal(dim1=1, dim2=2)
        trace = var.sum(1)
        return x, cov / (trace[:, None, None] + 1e-8), (var + 1e-8).sqrt(), trace

    x, cx, sx, tx = moments(pred)
    y, cy, sy, ty = moments(target)
    # Smoothed cosine remains finite for a flat student or a constant target.
    xy = (x * y).sum(2).mean(1)
    return dict(
        geo_corr=1 - (xy + 1e-8) / ((tx + 1e-8) * (ty + 1e-8)).sqrt(),
        geo_var=(sx - sy).square().sum(1) / (ty + 1e-6),
        geo_cov=(cx - cy).square().sum((1, 2)),
        anchor_trace_ratio=(tx + 1e-8) / (ty + 1e-8),
        white_conditional_mse=(pred - target).square().mean((1, 2)),
    )


def geometry(states, mb, link, offset, weight):
    pred = project(states, mb, link)
    target = torch.cat([r["z"][0, offset : offset + len(pred)] for r in mb], 1).to(
        pred.device
    )
    scale = pred.size(1) / link["depth"]
    values = {k: v.sum() * scale for k, v in terms(pred, target).items()}
    loss = weight * (
        values["geo_corr"] + 0.1 * values["geo_var"] + 0.1 * values["geo_cov"]
    )
    return loss, dict(values, link_loss=loss.detach())


def replay_data(args):
    from sft_pp8 import read_split

    root = Path(args.replay_dir)
    info = json.loads((root / "manifest.json").read_text())
    for name, digest in info["tokenizer"].items():
        if file_hash(Path(args.student) / name) != digest:
            raise ValueError("Replay tokenizer mismatch")
    train, val = (read_split(root, info, k) for k in ("train", "val"))
    if len({r["id"] for r in train + val}) != len(train) + len(val):
        raise ValueError("Duplicate replay conversation")
    if info["limit"] > args.micro_tokens or len(train) < args.replay_batch or not val:
        raise ValueError("Invalid replay size or sequence limit")
    random.Random(args.seed).shuffle(train)
    return train, val[:32]


def stop_reason(initial, current):
    if current["fixed_nll"] > initial["fixed_nll"] * 1.35:
        return "fixed_nll"
    if current["truncated"] > max(0.65, initial["truncated"] + 0.2):
        return "truncated"
    if current["blank_fraction"] > 0.1:
        return "blank_fraction"
    return None
