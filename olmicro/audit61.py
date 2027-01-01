"""Read-only D60 probes on fresh on-policy samples and matching real Dolma text."""

import argparse
import json
import os
from pathlib import Path
import re
from statistics import mean

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import load_model

import d48
import datadecide
import delta
import dolma
import link45
from night48 import read
from prepare import digest
from train import load_transformers


def select(root, run=None):
    if run is None:
        candidates = sorted((root / "runs").glob("night-d60-*/channels/args.json"))
        if not candidates:
            raise FileNotFoundError("No D60 channels/args.json under " + str(root))
        run = candidates[-1].parents[1]
    folder = run / "channels"
    checkpoints = [
        f.parent
        for base in (folder, folder / "rolling")
        for f in base.glob("step_*/checkpoint_complete")
        if re.fullmatch(r"step_\d{5}", f.parent.name)
        and f.is_file()
        and (f.parent / "model.safetensors").is_file()
        and (f.parent / "model.safetensors").stat().st_size
    ]
    if not checkpoints:
        raise FileNotFoundError(f"No complete D60 export in {folder}")
    return run, max(checkpoints, key=lambda x: x.name)


def summarize(matrix):
    a, b, c = [max(0, matrix[i][i]) ** 0.5 for i in range(3)]

    def cos(dot, x, y):
        return dot / (x * y) if x * y else None

    ab, ac, bc = matrix[0][1], matrix[0][2], matrix[1][2]
    return dict(
        channels_norm=a,
        weighted_cross_norm=b,
        ce_norm=c,
        channels_share=a / (a + b) if a + b else None,
        channels_cross=cos(ab, a, b),
        channels_ce=cos(ac, a, c),
        cross_ce=cos(bc, b, c),
        total_ce=cos(ac + bc, max(0, a * a + b * b + 2 * ab) ** 0.5, c),
    )


def gradient_matrices(params, grads):
    # Average each component across workers before computing its Gram matrix.
    result = {}
    for name, *parts in zip(params, *grads, strict=True):
        group = (
            ".".join(name.split(".")[:3])
            if name.startswith("model.layers.")
            else name.rsplit(".", 1)[0]
        )
        p = params[name]
        if group not in result:
            result[group] = torch.zeros(3, 3, device=p.device, dtype=torch.float64)
        for i in range(0, p.numel(), 2**22):
            block = p.new_zeros(3, min(2**22, p.numel() - i), dtype=torch.float32)
            for dst, g in zip(block, parts, strict=True):
                if g is not None:
                    dst.copy_(g.detach().reshape(-1)[i : i + dst.numel()])
            if dist.is_initialized():
                dist.all_reduce(block)
                block.div_(dist.get_world_size())
            result[group] += (block @ block.T).double()
    result["all"] = sum(result.values())
    result["blocks"] = sum(
        v for k, v in result.items() if k.startswith("model.layers.")
    )
    return dict(zip(result, torch.stack(list(result.values())).tolist(), strict=True))


def probe(net, teacher, windows, prefix, response, seed):
    s = net.student
    s.eval()
    ids, valid, top = link45.rollout(
        s, windows[:, :prefix].contiguous(), response, top16=True
    )
    s.train()
    params = dict(s.named_parameters())
    count = valid.sum().float()
    world = 1
    if dist.is_initialized():
        dist.all_reduce(count)
        world = dist.get_world_size()
    geom, cross = net(teacher, ids, valid, top, seed, audit_terms=True)

    def grad(loss, retain=False):
        return torch.autograd.grad(
            loss, tuple(params.values()), allow_unused=True, retain_graph=retain
        )

    g = grad(geom * (world / count), True)
    h = grad(cross * (world / count))
    states = s.model(
        windows[:, : prefix + response - 1], use_cache=False
    ).last_hidden_state
    x = states[:, prefix - 1 :].reshape(-1, states.shape[-1])
    y = windows[:, prefix : prefix + response].reshape(-1)
    ce = F.cross_entropy(s.lm_head(x).float(), y)
    c = grad(ce)
    losses = torch.stack(
        (geom.detach() / count, cross.detach() / count, ce.detach() / world)
    )
    if dist.is_initialized():
        dist.all_reduce(losses)
    return dict(
        losses=dict(
            zip(("channels", "weighted_cross", "ce"), losses.tolist(), strict=True)
        ),
        grad=gradient_matrices(params, (g, h, c)),
    )


@torch.no_grad()
def geometry(x, y, teacher_basis):
    # Separate documents for fitting and checking rotations. Same positions across layers.
    def grams(states):
        return torch.stack([delta.gram(h, True) for h in states])

    a, b = x.shape[1] // 2, y.shape[1] // 2
    assert a == b
    ucka = grams(x[:, a:]) @ grams(y[:, a:]).T
    x, y = x.float(), y.float()
    rms = x[:, a:].square().mean((1, 2)).sqrt() / y[:, a:].square().mean(
        (1, 2)
    ).sqrt().clamp_min(1e-12)
    x = x - x[:, :a].mean(1, keepdim=True)
    y = y - y[:, :a].mean(1, keepdim=True)
    sx, ty = x @ teacher_basis, y @ teacher_basis

    def explained(z, h):
        def energy(v):
            v = v[:, a:]
            return (v - v.mean(1, keepdim=True)).square().sum((1, 2))

        return energy(z) / energy(h).clamp_min(1e-12)

    u, _, vh = torch.linalg.svd(
        sx[:, :a].transpose(1, 2) @ ty[:, :a], full_matrices=False
    )

    def cosine(z):
        return F.cosine_similarity(z[:, a:], ty[:, a:], dim=-1).mean(1)

    return dict(
        ucka=ucka,
        rms_s_over_t=rms,
        student_variance=explained(sx, x),
        teacher_variance=explained(ty, y),
        cos_before=cosine(sx),
        cos_after=cosine(sx @ (u @ vh)),
    )


@torch.no_grad()
def representations(net, teacher, windows, prefix, response):
    rows = [
        dict(ids=w, start=prefix, positions=list(range(prefix, prefix + response, 2)))
        for w in windows.tolist()
    ]

    def capture(m):
        states = link45.capture(m.eval(), rows, windows.device)[0]
        return torch.stack([states[i] for i in range(len(states) - 1)])

    stats = geometry(
        capture(net.student), capture(teacher), net.right["hidden"]["basis"].float()
    )
    for v in stats.values():
        if dist.is_initialized():
            dist.all_reduce(v)
            v.div_(dist.get_world_size())
    return {k: v.tolist() for k, v in stats.items()}


def report(probes, rep):
    g = {}
    for key in probes[0]["grad"]:
        matrices = [p["grad"][key] for p in probes]
        g[key] = summarize(torch.tensor(matrices, dtype=torch.float64).mean(0).tolist())
    u = torch.tensor(rep["ucka"])
    rep.update(
        diagonal=u.diag().mean().item(), best_teacher_1based=(u.argmax(1) + 1).tolist()
    )
    print(
        "group  Channels  Cross_x0.1  CE  share  cos(Ch,X) cos(Ch,CE) cos(X,CE) cos(total,CE)"
    )
    for k in ("all", "blocks", *(key for key in g if key not in ("all", "blocks"))):
        print(k, *("n/a" if v is None else f"{v:.5g}" for v in g[k].values()))
    print(
        "U-CKA diagonal",
        rep["diagonal"],
        "best teacher layers",
        rep["best_teacher_1based"],
    )
    print(
        "Layer means",
        {
            k: round(mean(rep[k]), 5)
            for k in (
                "rms_s_over_t",
                "student_variance",
                "teacher_variance",
                "cos_before",
                "cos_after",
            )
        },
        flush=True,
    )
    return dict(gradients=g, representations=rep, probes=probes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "out", "run"):
        parser.add_argument("--" + key, type=Path, required=key != "run")
    args = parser.parse_args()
    root = args.root
    run, ckpt = select(root, args.run)
    cfg = read(run / "channels/args.json")
    audit = read(run / "audit/report.json")
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    ids = cfg["dolma_eval_ids"]
    if (
        datadecide.SIZE != "300m-31250"
        or cfg["pair"] != datadecide.LATE_PAIR
        or audit["pair"] != cfg["pair"]
        or cfg["link06"] != "d57-channels"
        or cfg["seed"] != 221
        or cfg["batch"] != 64
        or world != 8
        or cfg["micro"] != 8
        or len(set(ids)) != 512
        or len(ids) != 512
        or set(ids).intersection(read(run / "channels/prompt_ids.json"))
    ):
        parser.error("Expected D60 with 8 GPUs and original holdout")
    if rank == 0:
        print("D61 original vs", ckpt, flush=True)
        args.out.mkdir()
    mix, meta = dolma.load(root, datadecide.TOK)
    if meta["sha256"] != cfg["train_sha256"] or min(ids) < 0 or max(ids) >= len(mix):
        raise ValueError("Invalid Dolma holdout")
    factory = load_transformers()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        hashes = datadecide.verified(root)

        def load(role):
            if (
                digest(root / role / "model.safetensors")
                != hashes[role + "/model.safetensors"]
            ):
                raise ValueError("Changed " + role)
            return (
                factory.from_pretrained(
                    root / role,
                    local_files_only=True,
                    dtype=torch.bfloat16,
                    attn_implementation="sdpa",
                )
                .cuda()
                .eval()
            )

        t = load("teacher").requires_grad_(False)
        s = load("student").requires_grad_(True)
        net = d48.prepare(
            s, root, run / "calibration/components.pt", "channels", 1, d50_a=True
        )
        if net.left["digest"] != audit["adapter_sha256"]:
            raise ValueError("Changed D60 calibration")
        net.left["link06_mode"] = "d57-channels"
        d48.random_groups(net.left, cfg["seed"], ("hidden",))
        result = dict(run=str(run), checkpoint=str(ckpt), ids=ids[:256], snapshots={})
        for step in (0, int(ckpt.name[5:])):
            if step:
                load_model(
                    s, str(ckpt / "model.safetensors"), strict=True, device="cpu"
                )
            probes = []
            for i in range(4):
                if rank == 0:
                    print("Snapshot", step, "probe", i + 1, "/ 4", flush=True)
                batch = ids[i * 64 : (i + 1) * 64][rank::world]
                windows = torch.as_tensor(mix[batch], device="cuda", dtype=torch.long)
                seed = cfg["seed"] + i + 1
                torch.cuda.manual_seed(seed * world + rank)
                if i == 0:
                    rep = representations(
                        net, t, windows, cfg["prefix"], cfg["response"]
                    )
                else:
                    probes.append(
                        probe(net, t, windows, cfg["prefix"], cfg["response"], seed)
                    )
            if rank == 0:
                result["snapshots"][step] = report(probes, rep)
                path = args.out / "report.json"
                path.write_text(json.dumps(result, indent=2, allow_nan=False))
                print(path, flush=True)
            dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
