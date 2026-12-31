"""Dense hidden-state matching through paired context anchors."""

import json
import os
import shutil
import torch
import torch.distributed as dist
import torch.nn.functional as F

import link45
import d48
from delta import gram
from geometry import project
from train import export


def prompts(order, reserved, count, seed):
    pool = link45.training_ids(order, reserved, len(order) - len(reserved))
    if not len(pool):
        raise ValueError("No training prompts")
    epochs = [pool]
    rng = torch.Generator().manual_seed(seed + 1)
    while len(epochs) * len(pool) < count:
        epochs.append(pool[torch.randperm(len(pool), generator=rng)])
    return torch.cat(epochs)[:count]


def mapping(xs, ys, diagonal):
    a, b = len(xs), len(ys)
    cka = (
        torch.stack([gram(x, True) for x in xs])
        @ torch.stack([gram(y, True) for y in ys]).T
    )
    if diagonal:
        if a != b:
            raise ValueError("Diagonal mapping requires equal depths")
        return torch.eye(a, device=cka.device), cka

    return soft_map(cka), cka


def soft_map(cka):
    a, b = cka.shape

    def depth(n):
        return (torch.arange(n, device=cka.device) + 0.5) / n

    scores = cka - 0.25 * (depth(a)[:, None] - depth(b)).abs()
    top, idx = scores.topk(min(3, b), dim=1)
    return torch.zeros_like(scores).scatter_(1, idx, (top / 0.05).softmax(1))


def bank(states, side):
    data = []
    for i, x in enumerate(states):
        if i == len(states) - 1:
            mean = x.mean(0)
            z = x - mean
        else:
            mean = side["hidden"]["mean"][i]
            z = project(x, side["hidden"], i)
        data.append(
            (
                mean,
                F.normalize(z, dim=-1),
                z.square().sum(-1).mean().sqrt().clamp_min(1e-6),
            )
        )
    return data


def profile(x, side, i):
    mean, anchors, scale = side["bank"][i]
    z = x.float() - mean
    if i < len(side["bank"]) - 1:
        z = z @ side["hidden"]["basis"][i]
    return F.normalize(z, dim=-1) @ anchors.T, z.norm(dim=-1) / scale


def distance(s, t, groups):
    x, r = s
    y, q = t

    def angular(a, b):
        return 0.5 * (
            F.normalize(a, dim=-1, eps=1e-6) - F.normalize(b, dim=-1, eps=1e-6)
        ).square().sum(-1)

    term = angular(x, y) + 0.1 * ((r + 1e-6).log() - (q + 1e-6).log()).square()
    for p in groups:
        a, b = [v.index_select(1, p).unflatten(1, (-1, 8)) for v in (x, y)]
        term = term + angular(a, b).mean(-1) / len(groups)
    return term.sum()


def hidden_loss(states, ts, left, right):
    targets = [profile(ts[j], right, j) for j in range(len(ts) - 1)]
    total = 0.0
    for i, edges in enumerate(left["edges"]):
        x = states[i].float()
        leaf = x.detach().requires_grad_()
        s = profile(leaf, left, i)
        part = sum(w * distance(s, targets[j], left["groups"][i]) for j, w in edges)
        grad = torch.autograd.grad(part, leaf)[0]
        total = total + part.detach() + ((x - x.detach()) * grad).sum()
    return total / len(left["edges"])


@torch.no_grad()
def calibrate(student, teacher, windows, a, left, right):
    device = next(student.parameters()).device
    student.eval()
    rng = torch.Generator().manual_seed(a.seed)

    def collect(windows, count):
        ss, tt = [], []
        for batch in windows.split(16):
            ids, mask = link45.rollout(
                student, batch[:, : a.prefix].to(device, torch.long), a.response
            )
            rows = link45.records(ids, mask, True)
            for net, store in ((student, ss), (teacher, tt)):
                states, _, last, _ = link45.capture(net, rows, device)
                end = torch.cat(
                    [last[k, row["positions"]] for k, row in enumerate(rows)]
                )
                store.append([states[i] for i in range(len(states) - 1)] + [end])
        idx = torch.randperm(sum(len(v[0]) for v in ss), generator=rng)[:count].to(
            device
        )
        if len(idx) != count:
            raise ValueError("Insufficient calibration positions")
        return [
            [
                torch.cat(v).index_select(0, idx).float()
                for v in zip(*store, strict=True)
            ]
            for store in (ss, tt)
        ]

    with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
        if device.type == "cuda":
            torch.cuda.manual_seed(a.seed + 6000)
        s, t = collect(windows[:128], 1024)
        x, y = collect(windows[128:192], 512)
    weights, cka = mapping(x[:-1], y[:-1], a.link06 == "diagonal")
    return dict(student=bank(s, left), teacher=bank(t, right), weights=weights, cka=cka)


def prepare(adapter, teacher, windows, a, rank):
    path = a.out / "anchors.pt"
    device = next(teacher.parameters()).device
    left, right = adapter.left, adapter.right
    if rank == 0:
        if a.anchor_source:
            from pathlib import Path

            src = Path(a.anchor_source)
            cfg = json.loads((src / "args.json").read_text())
            own = json.loads((a.out / "args.json").read_text())
            keys = (
                "pair",
                "train_sha256",
                "dolma_eval_ids",
                "seed",
                "prefix",
                "response",
                "adapter_sha256",
                "batch",
                "lr",
            )
            if (
                cfg["link06"]
                != (
                    "d55-c"
                    if getattr(a, "ranking_source", None) or a.link06 == "d56-a"
                    else "diagonal"
                )
                or a.link06
                not in ("ucka", "b", "c", "d55-c", "d56-a", "d56-b", "d56-c")
                or any(cfg[k] != own[k] for k in keys)
            ):
                raise ValueError("Incompatible Link v0.6 calibration")
            data = torch.load(src / "anchors.pt", weights_only=True, map_location="cpu")
            if a.link06 == "ucka":
                data["weights"] = soft_map(data["cka"])
        else:
            data = calibrate(adapter.student, teacher, windows, a, left, right)
        torch.save(data, path)
    dist.barrier()
    data = torch.load(path, map_location=device, weights_only=True)
    left["bank"], right["bank"] = data["student"], data["teacher"]
    left["link06_mode"] = a.link06
    if a.link06 in ("c", "d55-c", "d56-b", "d56-c"):
        d48.random_groups(left, a.seed, ("hidden",))
    weights = data["weights"]
    if not torch.isfinite(weights).all():
        raise ValueError("Nonfinite layer map")
    left["edges"] = [
        [(j, w) for j, w in enumerate(row) if w > 0] for row in weights.tolist()
    ]
    left["groups"] = d48.native_groups(1024, len(weights), a.seed, device)
    if rank == 0:

        def effective_rank(entry):
            singular = torch.linalg.svdvals(entry[1])
            return (
                singular.square().sum().square()
                / singular.pow(4).sum().clamp_min(1e-12)
            ).item()

        report = dict(
            student_participation_ratio=[effective_rank(v) for v in left["bank"]],
            teacher_participation_ratio=[effective_rank(v) for v in right["bank"]],
            edges=left["edges"],
            cka=data["cka"].tolist(),
            teacher_mass=weights.sum(0).tolist(),
        )
        (a.out / "mapping.json").write_text(json.dumps(report, allow_nan=False))
        print("Link v0.6", a.link06, "teacher mass", report["teacher_mass"], flush=True)


def save_best(student, a, step, previous):
    root = a.out / "best"
    root.mkdir(exist_ok=True)
    dest = root / f"step_{step:05d}"
    export(student, a.root / "teacher", dest)
    tmp = root / ".latest.tmp"
    tmp.symlink_to(dest.name, target_is_directory=True)
    os.replace(tmp, root / "latest")
    if previous:
        shutil.rmtree(root / f"step_{previous:05d}")


def timed_stop(elapsed, limit):
    return elapsed >= limit - 60
