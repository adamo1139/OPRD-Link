"""D64 feature matching audit on held-out D60 Dolma documents."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import datadecide
import dolma
from night48 import read
from train import load_transformers


def linear_sum_assignment(cost):
    """Find a minimum-cost assignment using the Hungarian algorithm."""
    cost = np.asarray(cost, dtype=np.float64)
    if cost.ndim != 2 or cost.shape[0] != cost.shape[1]:
        raise ValueError("Expected a square cost matrix")
    n = cost.shape[0]
    u = np.zeros(n + 1)
    v = np.zeros(n + 1)
    match = np.zeros(n + 1, dtype=np.int64)
    way = np.zeros(n + 1, dtype=np.int64)
    for i in range(1, n + 1):
        match[0] = i
        j0 = 0
        minimum = np.full(n + 1, np.inf)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = match[j0]
            candidates = cost[i0 - 1] - u[i0] - v[1:]
            improve = (~used[1:]) & (candidates < minimum[1:])
            minimum[1:][improve] = candidates[improve]
            way[1:][improve] = j0
            remaining = np.where(used[1:], np.inf, minimum[1:])
            j1 = int(np.argmin(remaining)) + 1
            delta = minimum[j1]
            u[match[used]] += delta
            v[used] -= delta
            minimum[~used] -= delta
            j0 = j1
            if match[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            match[j0] = match[j1]
            j0 = j1
    cols = np.empty(n, dtype=np.int64)
    cols[match[1:] - 1] = np.arange(n)
    return np.arange(n), cols


def centered(x, mean=None):
    return x - (x.mean(0) if mean is None else mean)


def cka(x, y):
    cross = x.T @ y
    return cross.square().sum() / (
        (x.T @ x).square().sum() * (y.T @ y).square().sum()
    ).sqrt().clamp_min(1e-20)


def cosine(x, y):
    return F.cosine_similarity(x, y, dim=-1, eps=1e-12).mean().item()


def fit_pair(xf, yf, xc, yc, dim):
    xm, ym = xf.mean(0), yf.mean(0)
    xf, xc = centered(xf, xm), centered(xc, xm)
    yf, yc = centered(yf, ym), centered(yc, ym)
    _, _, vx = torch.linalg.svd(xf, full_matrices=False)
    _, _, vy = torch.linalg.svd(yf, full_matrices=False)
    bx, by = vx[:dim].T, vy[:dim].T
    sx, sy, tx, ty = xf @ bx, xc @ bx, yf @ by, yc @ by
    sx = sx / sx.square().sum(0).sqrt().clamp_min(1e-12)
    tx = tx / tx.square().sum(0).sqrt().clamp_min(1e-12)
    corr = sx.T @ tx
    ri, ci = linear_sum_assignment(-corr.abs().cpu().numpy())
    sign = corr[ri, ci].sign()
    u, _, vh = torch.linalg.svd((xf @ bx).T @ (yf @ by), full_matrices=False)
    shared_s, shared_t = xc @ by, yc @ by
    matched_s, matched_t = sy[:, ri] * sign, ty[:, ci]
    return dict(
        shared_teacher_pca_cosine=cosine(shared_s, shared_t),
        separate_pca_cosine=cosine(sy, ty),
        matched_features_cosine=cosine(matched_s, matched_t),
        procrustes_cosine=cosine(sy @ (u @ vh), ty),
        matched_feature_abs_correlation=float(corr[ri, ci].abs().mean()),
        matched_feature_check_correlation=float(
            F.cosine_similarity(
                centered(matched_s).T, centered(matched_t).T, dim=-1
            ).mean()
        ),
        assignments=[int(i) for i in ci],
        signs=sign.tolist(),
    )


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--fit-windows", type=int, default=64)
    p.add_argument("--check-windows", type=int, default=32)
    p.add_argument("--positions", type=int, default=16)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--checkpoint", type=Path)
    a = p.parse_args()
    cfg = read(a.run / "channels/args.json")
    ids = cfg["dolma_eval_ids"][: a.fit_windows + a.check_windows]
    if len(set(ids)) != a.fit_windows + a.check_windows or set(ids) & set(
        read(a.run / "channels/prompt_ids.json")
    ):
        raise ValueError("Need distinct held-out windows disjoint from training")
    data, meta = dolma.load(a.root, datadecide.TOK)
    if meta["sha256"] != cfg["train_sha256"]:
        raise ValueError("Dolma dataset differs from D60")
    a.out.mkdir(parents=True, exist_ok=False)
    factory = load_transformers()
    models = [
        factory.from_pretrained(
            a.root / role,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .cuda()
        .eval()
        for role in ("student", "teacher")
    ]
    if a.checkpoint:
        from safetensors.torch import load_model

        path = a.checkpoint / "model.safetensors"
        if not path.is_file():
            raise FileNotFoundError(path)
        load_model(models[0], str(path), strict=True, device="cuda")
        print("Student checkpoint", a.checkpoint, flush=True)
    points = [[], []]
    for number, idx in enumerate(ids):
        tokens = (
            torch.from_numpy(np.array(data[idx, :1024], dtype=np.int64))
            .cuda()
            .unsqueeze(0)
        )
        position = torch.linspace(128, 1023, a.positions, device="cuda").long()
        for model, result in zip(models, points, strict=True):
            hs = model.model(
                tokens, output_hidden_states=True, use_cache=False
            ).hidden_states
            result.append(torch.stack([v[0, position].float().cpu() for v in hs[1:]]))
        if (number + 1) % 16 == 0:
            print("Captured windows", number + 1, "/", len(ids), flush=True)
    s, t = [torch.cat(x, dim=1) for x in points]
    n = a.fit_windows * a.positions
    sf, sc, tf, tc = s[:, :n].cuda(), s[:, n:].cuda(), t[:, :n].cuda(), t[:, n:].cuda()
    if a.dim > min(n, s.shape[-1], t.shape[-1]):
        raise ValueError("PCA dimension too large for samples or width")
    # Match layers using fit data only; all scores below use held-out documents.
    matrices = []
    for xs, ys in ((sf, tf), (sc, tc)):
        gram_s = torch.stack([centered(x) @ centered(x).T for x in xs])
        gram_t = torch.stack([centered(y) @ centered(y).T for y in ys])
        gram_s = F.normalize(gram_s.flatten(1), dim=1)
        gram_t = F.normalize(gram_t.flatten(1), dim=1)
        matrices.append((gram_s @ gram_t.T).cpu())
    fit, check = matrices
    best = fit.argmax(1)
    output = dict(
        pair=cfg["pair"],
        checkpoint=str(a.checkpoint) if a.checkpoint else "original",
        data_sha256=meta["sha256"],
        fit_ids=ids[: a.fit_windows],
        check_ids=ids[a.fit_windows :],
        positions=a.positions,
        dim=a.dim,
        cka_fit=fit.tolist(),
        cka_check=check.tolist(),
        matched_teacher_layers_1based=(best + 1).tolist(),
        diagonal_cka_check=check.diag().mean().item(),
        matched_cka_check=check[torch.arange(len(best)), best].mean().item(),
        layers=[],
    )
    for i, j in enumerate(best.tolist()):
        same = fit_pair(sf[i], tf[i], sc[i], tc[i], a.dim)
        matched = same if i == j else fit_pair(sf[i], tf[j], sc[i], tc[j], a.dim)
        output["layers"].append(
            dict(student=i + 1, teacher=j + 1, diagonal=same, matched=matched)
        )
        print(
            "layer",
            i + 1,
            "teacher",
            j + 1,
            "CKA",
            round(check[i, j].item(), 4),
            "shared",
            round(matched["shared_teacher_pca_cosine"], 4),
            "features",
            round(matched["matched_features_cosine"], 4),
            "rotation",
            round(matched["procrustes_cosine"], 4),
            flush=True,
        )
    (a.out / "report.json").write_text(json.dumps(output, indent=2, allow_nan=False))
    print(
        "D64 diagonal/matched held-out CKA",
        output["diagonal_cka_check"],
        output["matched_cka_check"],
        flush=True,
    )
    print(a.out / "report.json", flush=True)


if __name__ == "__main__":
    main()
