"""Calibrate per-layer feature matches on shared contexts, then validate them."""

import json
import sys
from pathlib import Path
import torch
import torch.distributed as dist
import torch.nn.functional as F

from audit64 import linear_sum_assignment

sys.path.append(str(Path(__file__).resolve().parents[1]))
from features import capture, feature  # noqa: E402


@torch.no_grad()
def fit(xs, xt, dim):
    n = len(xs) * 2 // 3
    if n < dim or len(xs) - n < 2:
        raise ValueError("Insufficient feature matching samples")
    ms, mt = xs[:n].mean(0), xt[:n].mean(0)
    xs, xt = xs - ms, xt - mt
    _, _, vs = torch.linalg.svd(xs[:n], full_matrices=False)
    _, _, vt = torch.linalg.svd(xt[:n], full_matrices=False)
    bs, bt = vs[:dim].T.contiguous(), vt[:dim].T.contiguous()
    s, t = xs @ bs, xt @ bt
    corr = F.normalize(s[:n], dim=0).T @ F.normalize(t[:n], dim=0)
    ri, ci = linear_sum_assignment(-corr.abs().cpu().numpy())
    perm = torch.as_tensor(ci, device=xs.device)
    sign = corr[ri, ci].sign()
    check = F.cosine_similarity((s[n:] * sign).T, t[n:, perm].T, dim=1)
    return bs, bt[:, perm], ms, mt, sign, float(check.mean())


@torch.no_grad()
def configure(adapter, teacher, windows, args, rank, world):
    device = next(teacher.parameters()).device
    depth = len(adapter.student.model.layers)
    sw = adapter.student.config.hidden_size
    tw = teacher.config.hidden_size
    dim = min(256, sw, tw)
    sb = torch.empty(depth, sw, dim, device=device)
    tb = torch.empty(depth, tw, dim, device=device)
    sm = torch.empty(depth, sw, device=device)
    tm = torch.empty(depth, tw, device=device)
    signs = torch.empty(depth, dim, device=device)
    checks = torch.empty(depth, device=device)
    if rank == 0:
        student = adapter.student.eval()
        teacher.eval()
        s, t = [], []
        for start in range(0, 96, 4):
            batch = windows[start : start + 4, :1024]
            rows = [
                dict(ids=w.tolist(), start=128, positions=list(range(128, 1024, 64)))
                for w in batch
            ]
            ss = capture(student, rows, device)[0]
            tt = capture(teacher, rows, device)[0]
            s.append(torch.stack([feature(ss, i, "hidden") for i in range(depth)]))
            t.append(torch.stack([feature(tt, i, "hidden") for i in range(depth)]))
            print("Feature calibration windows", start + len(batch), "/ 96", flush=True)
        s, t = torch.cat(s, 1), torch.cat(t, 1)
        for i in range(depth):
            sb[i], tb[i], sm[i], tm[i], signs[i], checks[i] = fit(s[i], t[i], dim)
        print("Feature match held-out correlations", checks.tolist(), flush=True)
    for tensor in (sb, tb, sm, tm, signs, checks):
        dist.broadcast(tensor, src=0)
    adapter.left["feature_match"] = dict(sb=sb, tb=tb, sm=sm, tm=tm, sign=signs)
    if rank == 0:
        (args.out / "feature_match.json").write_text(
            json.dumps(
                dict(
                    dim=dim,
                    fit_windows=64,
                    check_windows=32,
                    check_correlation=checks.tolist(),
                ),
                indent=2,
                allow_nan=False,
            )
        )
