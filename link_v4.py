"""LINK v0.4. Fixed White Conditional coordinates, global gradients and SFT replay."""

import json
import random
from pathlib import Path

import torch

from geometry import file_hash
from link_v3 import project


def next_share(history):
    """Fraction of the LINK gradient budget for the next update."""
    if len(history) < 50:
        return 0.0
    return 0.75 * min(1.0, max(0.0, (0.030 - sum(history) / len(history)) / 0.010))


def spectral_loss(a, b, mode):
    """Batched raw covariance matrices, one per local block."""
    if mode == "spectrum":

        def spectrum(c):
            eig = torch.linalg.eigvalsh(c).clamp_min(0) + 1e-8
            return (eig / eig.sum(-1, keepdim=True)).sqrt()

        return (spectrum(a) - spectrum(b)).square().sum(-1)
    if mode != "bw":
        raise ValueError(mode)
    # L^T A L has the same spectrum as B^(1/2) A B^(1/2), B = L L^T.
    # B is a fixed target. Use double precision for rank-deficient batches.
    ridge = 1e-8 * torch.eye(a.size(-1), dtype=torch.double, device=a.device)
    x, y = a.double() + ridge, b.double() + ridge
    factor = torch.linalg.cholesky(y)
    eig = torch.linalg.eigvalsh(factor.mT @ x @ factor)
    d = (x + y).diagonal(dim1=-2, dim2=-1).sum(-1) - 2 * eig.clamp_min(
        1e-18
    ).sqrt().sum(-1)
    return (d.clamp_min(0) / (b.diagonal(dim1=-2, dim2=-1).sum(-1) + 1e-6)).float()


def terms(pred, target, extra=None):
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
        return x, cov, (var + 1e-8).sqrt(), trace

    x, cx, sx, tx = moments(pred)
    y, cy, sy, ty = moments(target)
    # Smoothed cosine remains finite for a flat student or a constant target.
    xy = (x * y).sum(2).mean(1)
    result = {}
    if extra:
        # Form Gram matrices in FP64 before adding the ridge on short batches.
        def gram(z):
            z = z.double()
            return z.mT @ z / z.size(1)

        result["geo_" + extra] = spectral_loss(gram(x), gram(y), extra).float()
    cx = cx / (tx[:, None, None] + 1e-8)
    cy = cy / (ty[:, None, None] + 1e-8)
    return dict(
        **result,
        geo_corr=1 - (xy + 1e-8) / ((tx + 1e-8) * (ty + 1e-8)).sqrt(),
        geo_var=(sx - sy).square().sum(1) / (ty + 1e-6),
        geo_cov=(cx - cy).square().sum((1, 2)),
        anchor_trace_ratio=(tx + 1e-8) / (ty + 1e-8),
        white_conditional_mse=(pred - target).square().mean((1, 2)),
    )


GEO_TERMS = ("geo_corr", "geo_var", "geo_cov")


def equal_weights(stats):
    # Detached PP6 batch means. Keep correlation as the reference unit.
    scale = [max(stats[k], 1e-8) for k in GEO_TERMS]
    return tuple(scale[0] / v for v in scale)


def geometry(
    states, mb, link, offset, weight, cov_weight=0.1, coefficients=None, extra=None
):
    pred = project(states, mb, link)
    target = torch.cat([r["z"][0, offset : offset + len(pred)] for r in mb], 1).to(
        pred.device
    )
    scale = pred.size(1) / link["depth"]
    values = {k: v.sum() * scale for k, v in terms(pred, target, extra).items()}
    coeff = coefficients if coefficients is not None else (1.0, 0.1, cov_weight)
    loss = (
        weight * values["geo_" + extra]
        if extra
        else weight * sum(c * values[k] for c, k in zip(coeff, GEO_TERMS) if c)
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


def stop_reason(initial, current, nll_factor=1.35):
    if current["fixed_nll"] > initial["fixed_nll"] * nll_factor:
        return "fixed_nll"
    if current["truncated"] > max(0.65, initial["truncated"] + 0.2):
        return "truncated"
    if current["blank_fraction"] > 0.1:
        return "blank_fraction"
    return None


def published_step(run, root, mode):
    previous = json.loads((run / "args.json").read_text())
    step = previous["steps"]
    receipt = json.loads((run / "published.json").read_text())
    rev = receipt["url"].split("/")[-1]
    expected = f"https://huggingface.co/RockTheBoat/poziomka-instruct-OPRD-Link-v05-{mode}-{step}/tree/{rev}"
    if (
        previous["var_curriculum"] != mode
        or receipt["url"] != expected
        or len(rev) != 40
    ):
        raise ValueError("Wrong published geometry checkpoint")
    if file_hash(root / "model.safetensors") != receipt["sha256"]:
        raise ValueError("Published weights do not match the run")
    return step


def warm_start(args, adapter_identity, digest):
    """Validate a rolling export or the exact published curriculum checkpoint."""
    root = Path(args.student).resolve(strict=True)
    if getattr(args, "published_run", None):
        run = Path(args.published_run)
        step = published_step(run, root, args.var_curriculum)
        previous = json.loads((run / "args.json").read_text())
        for key in (
            "balance_gradients",
            "balance_interval",
            "balance_shares",
            "balance_ema",
        ):
            if previous[key] != getattr(args, key):
                raise ValueError(f"Balance mismatch: {key}")
    else:
        if (
            root.parent.name != "rolling"
            or not (root / "checkpoint_complete").is_file()
        ):
            raise ValueError("Expected a complete rolling checkpoint")
        step = int(root.name.removeprefix("step_"))
        if root.name != f"step_{step:05d}":
            raise ValueError("Invalid warm start folder")
        run = root.parent.parent
        previous = json.loads((run / "args.json").read_text())
    if not 0 < step < args.steps:
        raise ValueError("Invalid warm start step")
    for key in (
        "objective",
        "seed",
        "global_batch_size",
        "samples",
        "replay_batch",
        "replay_dir",
        "prompts",
        "eval_prompts",
        "eval_n",
        "max_seq_len",
        "max_new_tokens",
    ):
        if previous[key] != getattr(args, key):
            raise ValueError(f"Warm start mismatch: {key}")
    if previous["link_digest"] != digest or previous.get("warm_start"):
        raise ValueError("Expected an original LINK v4 run with the same adapter")
    from geometry import identity

    if identity(previous["student"]) != adapter_identity:
        raise ValueError("Wrong base student")
    for name in ("config.json", "tokenizer.json"):
        if file_hash(root / name) != adapter_identity[name]:
            raise ValueError(f"Inconsistent export: {name}")
    with (run / "metrics.jsonl").open() as f:
        baseline = json.loads(next(f))
    if not baseline.get("eval") or baseline["step"] != 0:
        raise ValueError("Missing original evaluation")
    return step, baseline


def checkpoint_budget(folder, student, rolling):
    """Always reserve a final export plus 1 GiB for logs and metadata."""
    import shutil

    size = sum(p.stat().st_size for p in Path(student).glob("*.safetensors"))
    if not size:
        raise ValueError("No student weights")
    free = shutil.disk_usage(folder).free
    if free < size + 2**30:
        raise OSError(
            f"Final checkpoint needs {(size + 2**30) / 2**30:.2f} GiB including reserve, available {free / 2**30:.2f} GiB"
        )
    return not rolling or free >= 2 * size + 2**30
