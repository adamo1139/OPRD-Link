"""Extend the D49 teacher hidden PCA while retaining its fitted prefix."""

import torch
import torch.distributed as dist
import link45
from calibration import Covariance
from features import microbatches
from prepare import digest


def extend(basis, m2):
    # Diagonalize within the orthogonal complement. Keep even null directions
    # for the full-width rotation, which never divides by singular values.
    out = []
    for prefix, cov in zip(basis, m2, strict=True):
        p = prefix.double()
        q = torch.linalg.qr(p, mode="complete").Q[:, p.size(1) :]
        _, vec = torch.linalg.eigh(q.T @ cov.double() @ q)
        out.append(torch.cat([p, q @ vec.flip(1)], dim=1).float())
    result = torch.stack(out)
    eye = torch.eye(result.size(-1), device=result.device)
    if not torch.allclose(result.mT @ result, eye, atol=2e-5, rtol=2e-5):
        raise ValueError("Invalid extended teacher basis")
    return result


@torch.no_grad()
def wide(adapter, teacher, windows, a, rank, world):
    device = windows.device if windows.is_cuda else next(teacher.parameters()).device
    cache = a.root / f"d53-hidden-{a.adapter_sha256}-{a.seed}-{a.calibration}.pt"
    basis = adapter.right["hidden"]["basis"]
    if basis.shape[1:] != (1024, 256):
        raise ValueError(f"Expected 1024 x 256 D49 PCA, found {basis.shape}")
    missing = [not cache.exists() if rank == 0 else None]
    dist.broadcast_object_list(missing, src=0)
    if missing[0]:
        rows = []
        with torch.random.fork_rng(devices=[device.index]):
            adapter.student.eval()
            for batch in windows[rank::world].split(32):
                ids, mask = link45.rollout(
                    adapter.student,
                    batch[:, : a.prefix].to(device, torch.long),
                    a.response,
                )
                rows.extend(link45.records(ids, mask, True))
        groups = [None] * world if rank == 0 else None
        dist.gather_object(rows, groups, dst=0)
        if rank == 0:
            rows = [r for group in zip(*groups, strict=True) for r in group]
            moments = Covariance(len(basis), basis.size(1), device)
            for batch in microbatches(
                rows[: int(0.8 * len(rows))], link45.OPTIONS["batch_tokens"], 32
            ):
                states, _, _, _ = link45.capture(teacher, batch, device)
                moments.update(states, "hidden")
            full = extend(basis, moments.m2)
            tmp = cache.with_suffix(".tmp")
            torch.save(full.cpu(), tmp)
            tmp.replace(cache)
        dist.barrier()
    full = torch.load(cache, map_location="cpu", weights_only=True)
    if (
        full.shape != (len(basis), 1024, 1024)
        or not torch.equal(full[:, :, :256], basis.cpu())
        or not torch.isfinite(full).all()
    ):
        raise ValueError("D53 PCA cache mismatch")
    if rank == 0:
        (a.out / "pca.sha256").write_text(digest(cache))
    return full.to(device)


def configure(adapter, mode, seed, full=None):
    from d48 import native_groups

    h = adapter.right["hidden"]
    basis = h["basis"]
    depth, width, dim = basis.shape
    if mode == "center":
        dim = width
    elif mode == "uncentered":
        h["mean"] = torch.zeros_like(h["mean"])
    elif mode == "orthogonal":
        rng = torch.Generator().manual_seed(seed + 1)
        h["basis"] = torch.stack(
            [
                torch.linalg.qr(torch.randn(width, dim, generator=rng)).Q
                for _ in range(depth)
            ]
        ).to(basis.device)
    elif mode in ("wide512", "wide1024"):
        dim = int(mode[4:])
        h["basis"] = full[:, :, :dim].contiguous()
    else:
        raise ValueError(mode)
    adapter.left["pca_groups"] = native_groups(dim, depth, seed, basis.device)
