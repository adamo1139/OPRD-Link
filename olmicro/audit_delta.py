"""D42. Fit on 96 training windows and check on 32 disjoint windows."""

import json
import torch
import torch.distributed as dist
from delta import trace, gram, weights, SPANS, DEPTH, TEMP
from prepare import PAIR


def matrices(points, debiased=False):
    return torch.stack(
        [gram(h, debiased) for h in points[1:]]
        + [gram(points[b].float() - points[a].float(), debiased) for a, b in SPANS]
    )


def features(points):
    x = torch.stack(points).float()
    return torch.cat([x[1:], x[1:] - x[:-1]])


def correlations(cross, ss, tt):
    scale = (ss * tt).clamp_min(1e-24).sqrt()
    return cross.diagonal(dim1=-2, dim2=-1).sum(-1) / scale


def compare(fit, check):
    # Orthogonal Procrustes for each best single-layer match. Fit and check
    # cross-products are sums of independently window-centered products.
    cross = fit[0].cpu()
    u, _, vh = torch.linalg.svd(cross, full_matrices=False)
    rotation = u @ vh
    c, ss, tt = [x.cpu() for x in check]
    return dict(
        raw=correlations(c, ss, tt).tolist(),
        aligned=(
            (rotation * c).sum((1, 2)) / (ss * tt).clamp_min(1e-24).sqrt()
        ).tolist(),
    )


@torch.no_grad()
def audit(a, models, mix, manifest, rank, world):
    device = next(models["student"].parameters()).device
    width = models["student"].config.hidden_size
    seed = 221
    ids = torch.randperm(len(mix), generator=torch.Generator().manual_seed(seed))[:128]
    types = models["student"].config.layer_types
    if len(types) != DEPTH or types != models["teacher"].config.layer_types:
        raise ValueError("Unexpected Olmicro layer types")

    def batches(indices):
        for idx in indices[rank::world]:
            x = torch.from_numpy(mix[idx.item(), :-1]).to(device, torch.long)[None]
            yield trace(models["student"], x)[0], trace(models["teacher"], x)[0]

    groups = {"fit": ids[:96], "check": ids[96:]}
    data = dict(
        pair=PAIR,
        sha256=manifest["sha256"],
        seed=seed,
        sequences=4000,
        spans=[[a + 1, b] for a, b in SPANS],
        layer_types=types,
        temperature=TEMP,
    )
    maps = {}
    null = torch.zeros(2, 2, DEPTH, DEPTH, device=device)
    rng = torch.Generator().manual_seed(4200 + rank)
    for split, indices in groups.items():
        size = DEPTH + len(SPANS)
        total = torch.zeros(2, size, size, device=device)
        for s, t in batches(indices):
            n = len(s[0])
            perm = torch.randperm(n, generator=rng).to(device)
            for u in (0, 1):
                left, right = matrices(s, u), matrices(t, u)
                total[u] += left @ right.T
                if split == "check":
                    shuffled = (
                        right[: 2 * DEPTH]
                        .view(-1, n, n)
                        .index_select(1, perm)
                        .index_select(2, perm)
                    )
                    null[u] += left[: 2 * DEPTH].view(2, DEPTH, -1) @ shuffled.view(
                        2, DEPTH, -1
                    ).transpose(1, 2)
                    del shuffled
                del left, right
        dist.all_reduce(total)
        total /= len(indices)
        data[split] = dict(ids=indices.tolist())
        for u, key in enumerate(("", "u_")):
            maps[key + split] = torch.stack(
                [
                    total[u, :DEPTH, :DEPTH],
                    total[u, DEPTH : 2 * DEPTH, DEPTH : 2 * DEPTH],
                ]
            )
            data[split][key + "residual"] = total[u, :DEPTH, :DEPTH].tolist()
            data[split][key + "delta"] = total[u, DEPTH:, DEPTH:].tolist()
        if rank == 0:
            print("CKA + U-CKA", split, "complete", flush=True)
    dist.all_reduce(null)
    null /= len(groups["check"])
    data["shuffled_check"] = {
        key: matrix.tolist()
        for key, matrix in zip(
            ("residual", "delta", "u_residual", "u_delta"),
            null.flatten(0, 1),
            strict=True,
        )
    }
    data["u_weights"] = weights(maps["u_fit"][1]).tolist()
    best = maps["fit"].argmax(-1)
    w = weights(maps["fit"][1])
    data["weights"] = w.tolist()
    match = (best + torch.arange(2, device=device)[:, None] * DEPTH).flatten()
    stats = []
    for indices in groups.values():
        cross = torch.zeros(2 * DEPTH, width, width, device=device)
        norms = torch.zeros(2, 2 * DEPTH, device=device)
        for s, t in batches(indices):
            x, y = features(s), features(t)[match]
            x -= x.mean(1, keepdim=True)
            y -= y.mean(1, keepdim=True)
            cross.baddbmm_(x.transpose(1, 2), y)
            norms[0] += x.square().sum((1, 2))
            norms[1] += y.square().sum((1, 2))
        dist.all_reduce(cross)
        dist.all_reduce(norms)
        stats.append((cross, *norms))
    if rank != 0:
        return
    aligned = compare(*stats)
    data["procrustes_check"] = aligned
    same = torch.tensor([[i == j for j in types] for i in types])
    for n, key in enumerate(("residual", "delta")):
        m = maps["check"][n].cpu()
        picks = best[n].cpu()
        selected = m[torch.arange(DEPTH), picks]
        sl = slice(n * DEPTH, (n + 1) * DEPTH)
        print(
            f"{key} check: diagonal {m.diag().mean():.4f}, matched {selected.mean():.4f}, shuffled {null[0, n].cpu()[torch.arange(DEPTH), picks].mean():.4f}, same type {m[same].mean():.4f}, different {m[~same].mean():.4f}"
        )
        print("teacher layer by student layer:", (picks + 1).tolist())
        up = maps["u_fit"][n].argmax(-1)
        uc = maps["u_check"][n]
        idx = torch.arange(DEPTH, device=device)
        print(
            f"U-CKA {key} check: diagonal {uc.diag().mean():.4f}, matched {uc[idx, up].mean():.4f}, shuffled {null[1, n, idx, up].mean():.4f}, changed vs CKA {(up != best[n]).sum().item()}/15, stable fit/check {(up == uc.argmax(-1)).sum().item()}/15"
        )
        print("U-CKA teacher layer by student layer:", (up + 1).tolist())
        print(
            "centered cosine before/after rotation:",
            *[round(sum(aligned[k][sl]) / DEPTH, 4) for k in ("raw", "aligned")],
        )
    fit = torch.tensor(data["fit"]["delta"])
    check = torch.tensor(data["check"]["delta"])
    print(
        "Mean check CKA for best teacher span selected on fit (rows student, columns teacher)"
    )
    lengths = torch.tensor([end - start for start, end in SPANS])
    sizes = (1, 2, 3, 5)
    print("span", *sizes)
    for k in sizes:
        row = []
        for j in sizes:
            block = fit[lengths == k][:, lengths == j]
            other = check[lengths == k][:, lengths == j]
            row.append(other.gather(1, block.argmax(1, keepdim=True)).mean().item())
        print(k, *[f"{v:.4f}" for v in row])
    print("weighted delta CKA on check:", (w * maps["check"][1]).sum(1).mean().item())
    for split in groups:
        for key in ("residual", "delta", "u_residual", "u_delta"):
            matrix = torch.tensor(data[split][key])
            labels = (
                [str(i + 1) for i in range(DEPTH)]
                if key.endswith("residual")
                else [f"{i}-{j}" for i, j in data["spans"]]
            )
            with (a.out / f"{split}-{key}.csv").open("w") as f:
                print("student/teacher", *labels, sep=",", file=f)
                for label, row in zip(labels, matrix.tolist(), strict=True):
                    print(label, *row, sep=",", file=f)
    out = a.out / "report.json"
    out.write_text(json.dumps(data, allow_nan=False))
    pointer = a.root / "runs/d42-latest.json"
    tmp = a.out / "latest.tmp"
    tmp.symlink_to(out.resolve())
    tmp.replace(pointer)
    print(out)
