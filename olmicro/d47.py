"""D47. Frozen D46 Link along the late student to teacher weight segment."""

import argparse
import json
import math
import os
from pathlib import Path
from statistics import mean

import torch
import torch.distributed as dist
import torch.nn.functional as F

import delta
import dolma
import late
import datadecide
import link45 as link
from train import load_transformers
from features import blocks, feature
from geometry import layer_loss, project
from link_v2 import local_output

ALPHAS = (0, 0.1, 0.25, 0.5, 0.75, 1)


def objectives(s, t, window, left, right, vocab, fixed, opt, audit48=False):
    device = window.device
    n = len(window) - 1
    rows = [dict(ids=window[:-1].tolist(), start=1, positions=list(range(n)))]
    # The teacher and the initial top-16 candidates stay fixed along the segment.
    if not fixed:
        with torch.no_grad():
            ts, ta, last, _ = link.capture(t, rows, device, extras=True)
            fixed.update(
                states=ts,
                aux=ta,
                targets=link.targets_for(ts, right, ta),
                logits=t.lm_head(last[0]).float(),
            )
    states, aux, h, _ = link.capture(s, rows, device, extras=True, components=True)
    logits = s.lm_head(h[0]).float()
    if "ids" not in fixed:
        fixed["ids"] = logits.detach().topk(16).indices
    ids = fixed["ids"]
    teacher = fixed["logits"]
    p, q = teacher.log_softmax(-1), logits.log_softmax(-1)
    qs = logits.gather(1, ids).log_softmax(-1)
    ps = teacher.gather(1, ids).log_softmax(-1)
    losses = dict(
        ce=F.nll_loss(q, window[1:]),
        forward_kl=(p.exp() * (p - q)).sum(-1).mean(),
        reverse_kl=(q.exp() * (q - p)).sum(-1).mean(),
        top16=(qs.exp() * (qs - ps)).sum(-1).mean(),
    )
    if audit48:
        import d48

        for mode in d48.MODES:
            if mode == "control":
                continue
            total, parts = d48.geometry(
                mode,
                states,
                aux,
                fixed["states"],
                fixed["aux"],
                left,
                right,
                audit=True,
            )
            losses[mode] = total / n
            if mode != "delta":
                for name, part in parts.items():
                    losses[mode + "." + name.removesuffix("_distance")] = part / n
        return losses
    layers = blocks(s)
    depth = len(layers)
    for k, key in enumerate(link.SIGNALS):
        edge = left[key]
        targets = fixed["targets"][k]
        diag = dict(edge, plan=torch.eye(depth, device=device) / depth)
        raw = ot = identity = cka = 0.0
        for i, layer in enumerate(layers):
            x = feature(states, i, key, aux)
            y = feature(fixed["states"], i, key, fixed["aux"])
            raw = raw + F.mse_loss(x, y)
            if key == "delta":
                cka = cka + 1 - delta.gram(x, True).dot(delta.gram(y, True))
            if key == "ffn":
                x = local_output(layer.mlp, aux[i]["input"])
            z = project(x, edge, i)
            args = (i, left["channel"], opt["edge_chunk"], opt["norm_weight"])
            ot = ot + layer_loss(z, targets, edge, *args)[0]
            # Slice out just the diagonal edge, retaining its calibrated transforms.
            single = {
                a: diag[a][:, i : i + 1] for a in ("plan", "rotation", "scale", "perm")
            }
            identity = identity + layer_loss(z, targets[i : i + 1], single, *args)[0]
        losses["raw_" + key] = raw / depth
        losses["link_" + key] = ot / n
        losses["diag_" + key] = identity / n
        if key == "delta":
            losses["delta_ucka"] = cka / depth
    seq = [dict(ids=rows[0]["ids"], top16=ids.tolist())]
    for key in ("embedding", "head"):
        count = opt["relation_anchors"]
        sample = link.sample_ids(seq, key, vocab, count, opt["relation_active"], 47)
        target = link.relation(link.table(t, key), sample, count)
        losses[key] = link.relation_loss(link.table(s, key), sample, count, target)
    losses["d46"] = (
        losses["top16"]
        + sum(
            opt[key + "_weight"] * losses["link_" + key]
            for key in ("hidden", "attention", "ffn")
        )
        + sum(opt[key + "_weight"] * losses[key] for key in ("embedding", "head"))
    )
    return losses


def groups(name):
    parts = name.split(".")
    if "layers" in parts:
        i = parts.index("layers")
        layer = f"layer{int(parts[i + 1]) + 1:02d}"
        module = parts[i + 2]
        family = {
            "self_attn": "attention",
            "linear_attn": "attention",
            "mlp": "ffn",
        }.get(module, "norm")
        return ("all", layer, family, layer + "." + family)
    return (
        "all",
        "embedding"
        if "embed_tokens" in parts
        else "head"
        if "lm_head" in parts
        else "other",
    )


@torch.no_grad()
def alignment(names, grad, ce, base, target):
    # Accumulate sufficient statistics, never flatten an entire 810M gradient.
    stats = {}
    for name, g, c, b, t in zip(names, grad, ce, base, target, strict=True):
        sums = torch.zeros(5, device=b.device, dtype=torch.float64)
        for sl in range(0, b.numel(), 2**22):

            def part(x):
                return x.detach().flatten()[sl : sl + 2**22].float()

            d = part(t) - part(b)
            x = part(g) if g is not None else torch.zeros_like(d)
            y = part(c) if c is not None else torch.zeros_like(d)
            sums += torch.stack([x @ x, y @ y, d @ d, x @ y, -(x @ d)])
        for k in groups(name):
            stats[k] = stats.get(k, 0) + sums
    result = {}
    for key, (xx, yy, dd, xy, xd) in zip(
        stats, torch.stack(list(stats.values())).tolist(), strict=True
    ):
        result[key] = dict(
            norm=math.sqrt(xx),
            cos_ce=xy / math.sqrt(xx * yy) if xx * yy else None,
            cos_step=xd / math.sqrt(xx * dd) if xx * dd else None,
            directional_derivative=-xd,
        )
    return result


@torch.no_grad()
def interpolate(params, base, target, a):
    for p, b, t in zip(params, base, target, strict=True):
        if a == 0 or a == 1:
            p.copy_(b if a == 0 else t)
        else:
            for dest, x, y in zip(
                *(v.flatten().split(2**22) for v in (p, b, t)), strict=True
            ):
                dest.copy_(x.float().lerp(y.float(), a))


def probe(s, t, window, left, right, vocab, opt, audit48=False):
    sp, tp = dict(s.named_parameters()), dict(t.named_parameters())
    if sp.keys() != tp.keys() or any(sp[k].shape != tp[k].shape for k in sp):
        raise ValueError("Parameter mismatch")
    params = list(sp.values())
    target = [tp[k] for k in sp]
    base = [v.detach().clone() for v in params]
    fixed = {}
    out = {}
    try:
        for a in ALPHAS:
            interpolate(params, base, target, a)
            with torch.set_grad_enabled(a in (0, 1)):
                losses = objectives(
                    s, t, window, left, right, vocab, fixed, opt, audit48
                )
                row = dict(
                    loss=dict(
                        zip(
                            losses,
                            torch.stack(list(losses.values())).detach().tolist(),
                            strict=True,
                        )
                    )
                )
                if torch.is_grad_enabled():

                    def grad(loss):
                        return torch.autograd.grad(
                            loss, params, retain_graph=True, allow_unused=True
                        )

                    ce = grad(losses["ce"])
                    row["grad"] = {
                        key: alignment(
                            sp,
                            ce if key == "ce" else grad(losses[key]),
                            ce,
                            base,
                            target,
                        )
                        for key in losses
                    }
                    del ce
                out[str(a)] = row
                del losses
    finally:
        interpolate(params, base, target, 0)
    return out


def average(rows):
    if isinstance(rows[0], dict):
        return {k: average([r[k] for r in rows]) for k in rows[0]}
    values = [v for v in rows if v is not None]
    return mean(values) if values else None


def show(report):
    print(
        "loss            "
        + " ".join(f"{a:9}" for a in ALPHAS)
        + "    cosCE  cosStep  norm@T"
    )

    def fmt(x):
        return "      --" if x is None else f"{x:8.4f}"

    for key in report["0"]["loss"]:
        g = report["0"]["grad"][key]["all"]
        end = report["1"]["grad"][key]["all"]
        print(
            f"{key:16}"
            + " ".join(f"{report[str(a)]['loss'][key]:9.5g}" for a in ALPHAS)
            + fmt(g["cos_ce"])
            + fmt(g["cos_step"])
            + f" {end['norm']:.3g}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--calibration-source", "--run", dest="run", type=Path)
    parser.add_argument("--windows", type=int, default=16)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--audit48", action="store_true")
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    world = dist.get_world_size()
    root = args.root
    run = args.run or next(
        (
            p.parent
            for p in sorted(
                (root / "runs").glob("link-d46-train-*/components.pt"), reverse=True
            )
        ),
        None,
    )
    if run is None:
        raise FileNotFoundError("Need a calibrated D46 run with components.pt")
    cfg = json.loads((run / "args.json").read_text())
    dd = cfg.get("datadecide", False)
    spec = datadecide if dd else late
    hashes = datadecide.verified(root) if dd else late.LATE_HASHES
    mix, manifest = dolma.load(root, datadecide.TOK if dd else None)
    ids = cfg["dolma_eval_ids"][: args.windows]
    prompts = json.loads((run / "prompt_ids.json").read_text())
    if (
        cfg["pair"] != spec.LATE_PAIR
        or cfg["objective"] != "link_v02_top16"
        or cfg["smoke"]
        or cfg["train_sha256"] != manifest["sha256"]
        or set(ids).intersection(prompts)
        or not 1 <= args.windows == len(set(ids))
        or not 4 <= args.tokens < mix.shape[1]
        or min(ids) < 0
        or max(ids) >= len(mix)
    ):
        raise ValueError("Invalid D46 source, holdout or probe size")
    if rank == 0:
        args.out.mkdir()
        print(
            "Calibration source",
            run,
            "windows",
            len(ids),
            "tokens each",
            args.tokens,
            flush=True,
        )
        for k, sha in hashes.items():
            if (
                k.startswith(("teacher/", "student/"))
                and late.digest(root / k.replace("student/", spec.DIRECTORY + "/"))
                != sha
            ):
                raise ValueError(f"Unexpected checkpoint file {k}")
    dist.barrier()
    factory = load_transformers()
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(root / "teacher/tokenizer.json"))
    vocab = sorted(
        set(tok.get_vocab().values())
        - {i for i, token in tok.get_added_tokens_decoder().items() if token.special}
    )
    if rank != 0:
        dist.barrier()
    s, t = [
        factory.from_pretrained(
            root / k,
            local_files_only=True,
            trust_remote_code=not dd,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .eval()
        .to(device)
        .requires_grad_(k != "teacher")
        for k in (spec.DIRECTORY, "teacher")
    ]
    if rank == 0:
        dist.barrier()
    left, right = [
        link.load_link(
            run / "components.pt", role, device, components=True, include_delta=True
        )
        for role in ("student", "teacher")
    ]
    if args.audit48:
        import eval_dolma

        all_ids = cfg["dolma_eval_ids"]
        if len(set(all_ids)) != 512 or set(all_ids).intersection(prompts):
            raise ValueError("Expected 512 held-out windows")
        ids = prompts[: args.windows]
        if len(set(ids)) != args.windows or args.windows > cfg["calibration"]:
            raise ValueError("Insufficient D46 calibration windows")
        windows = torch.as_tensor(
            mix[all_ids[rank::world]], device=device, dtype=torch.long
        )

        def score(net):
            return eval_dolma.gather_nll(net, windows, len(all_ids), rank, world)

        base = score(s)
        teacher = score(t)
        params = list(s.parameters())
        original = [p.detach().clone() for p in params]
        target = [dict(t.named_parameters())[k] for k, _ in s.named_parameters()]
        interpolate(params, original, target, 0.5)
        merge = score(s)
        interpolate(params, original, target, 0)
        del original
        if rank == 0:
            refs = dict(
                ids=all_ids,
                student=base.tolist(),
                teacher=teacher.tolist(),
                merge=merge.tolist(),
            )
            (args.out / "references.json").write_text(json.dumps(refs, allow_nan=False))
            print(
                "Full Dolma merge",
                eval_dolma.dolma_metrics(merge, base, teacher.mean().item()),
                flush=True,
            )
    for idx in ids[rank::world]:
        window = torch.as_tensor(
            mix[idx, : args.tokens + 1], device=device, dtype=torch.long
        )
        result = probe(
            s, t, window, left, right, vocab, cfg["link_options"], args.audit48
        )
        (args.out / f"window-{idx}.json").write_text(
            json.dumps(result, allow_nan=False)
        )
        print("Done window", idx, "rank", rank, flush=True)
    dist.barrier()
    if rank == 0:
        summary = average(
            [json.loads((args.out / f"window-{i}.json").read_text()) for i in ids]
        )
        report = dict(
            audit48=args.audit48,
            source=str(run),
            pair=cfg["pair"],
            adapter_sha256=left["digest"],
            dataset_sha256=manifest["sha256"],
            windows=ids,
            tokens=args.tokens,
            options=cfg["link_options"],
            mean_per_window=summary,
        )
        path = args.out / "report.json"
        path.write_text(json.dumps(report, indent=2, allow_nan=False))
        show(summary)
        print(path)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
