"""Frozen component experiments on saved calibration sequences."""

import argparse
from contextlib import ExitStack
from itertools import combinations
import json
from pathlib import Path
import random
from statistics import mean
from types import SimpleNamespace
import torch
import torch.nn.functional as F

from common import load_model, read_jsonl, check_same_vocab
from calibration import calibrate
from features import capture, blocks, feature
from geometry import project, identity
from moe_fast import patch_model, moe_blocks
from probe_link import transport
from probe_readout import ROOT, LINK, resolve_link

CHANNELS = ("hidden", "delta", "attention", "ffn")


def device(m):
    return m.get_input_embeddings().weight.device


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False, default=str))
    tmp.replace(path)


def emit(path, record):
    with path.open("a") as f:
        print(json.dumps(record, allow_nan=False), file=f)


def module(layer, q):
    if q == "attention":
        return layer.attention if hasattr(layer, "attention") else layer.self_attn
    return layer.mlp


def mapped(data, role, dev):
    result = {"channel": data["channel"]}
    for q in CHANNELS:
        edge = data[q]
        tensors = dict(edge[role])
        if role == "student":
            tensors.update({k: edge[k] for k in ("rotation", "scale", "plan", "perm")})
        result[q] = {k: v.to(dev) for k, v in tensors.items()}
    return result


def projected(model, link, row):
    states, aux, last, _ = capture(model, [row], device(model), extras=True)
    return {
        q: torch.stack(
            [project(feature(states, i, q, aux), link[q], i) for i in range(len(aux))]
        )
        for q in CHANNELS
    }, last


@torch.no_grad()
def alignment(base, teacher, data, report, rows, out):
    sl = mapped(data, "student", device(base))
    tl = mapped(data, "teacher", device(teacher))
    results = {}
    for q in CHANNELS:
        r = report[q]
        plan = data[q]["plan"]
        results[q] = dict(
            student_evr=mean(report["student"]["evr"][q]),
            teacher_evr=mean(report["teacher"]["evr"][q]),
            effective=mean(r["effective_links_per_row"]),
            **{
                k: float((torch.tensor(r[k]) * plan).sum())
                for k in ("fit_cos", "cos", "shifted", "batch_std")
            },
        )
    entries = []
    for j, row in enumerate(rows):
        xs, _ = projected(base, sl, row)
        ys, _ = projected(teacher, tl, row)
        for q in CHANNELS:
            e = sl[q]
            target = ys[q].to(device(base))
            for i, x in enumerate(xs[q]):
                y = target @ e["rotation"][i].mT * e["scale"][i, :, None, None]
                v = transport(
                    x, y, e["plan"][i], e["perm"][i], sl["channel"], 0.1, True
                )
                entries.append(
                    dict(
                        row=j,
                        signal=q,
                        layer=i + 1,
                        **{k: float(t) for k, t in v.items()},
                    )
                )
    save(out / "edges.json", entries)
    for q in CHANNELS:
        for k in ("ceiling", "room", "coherence", "negative_mass"):
            results[q][k] = mean(r[k] for r in entries if r["signal"] == q)
    results["overlap"] = {
        a + "_" + b: float(torch.minimum(data[a]["plan"], data[b]["plan"]).sum())
        for a, b in combinations(CHANNELS, 2)
    }
    save(out / "A.json", results)
    return results


def input_hook(cache, key, dev, replay):
    def hook(m, args, kwargs):
        x = args[0] if args else kwargs["hidden_states"]
        if not replay:
            cache[key] = x.detach().to(dev)
        else:
            y = cache[key]
            if x.shape != y.shape:
                raise ValueError("Mismatched module input")
            if args:
                return (y, *args[1:]), kwargs
            return args, dict(kwargs, hidden_states=y)

    return hook


def tapped(model, row, cache, dev, replay=False):
    with ExitStack() as stack:
        for i, layer in enumerate(blocks(model)):
            for q in CHANNELS[2:]:
                stack.callback(
                    module(layer, q)
                    .register_forward_pre_hook(
                        input_hook(cache, (i, q), dev, replay), with_kwargs=True
                    )
                    .remove
                )
        return capture(model, [row], device(model), extras=True)[1]


def compensation(a, f):
    na, nf = a.norm(), f.norm()
    return dict(
        cos=float(F.cosine_similarity(a.flatten(), f.flatten(), dim=0)),
        ratio=float((a + f).norm() / (na + nf).clamp_min(1e-12)),
        attention_rms=float(a.square().mean().sqrt()),
        ffn_rms=float(f.square().mean().sqrt()),
        sum_rms=float((a + f).square().mean().sqrt()),
        token_cos=float(F.cosine_similarity(a, f).mean()),
        token_ratio=float(
            (
                (a + f).norm(dim=1) / (a.norm(dim=1) + f.norm(dim=1)).clamp_min(1e-12)
            ).mean()
        ),
    )


@torch.no_grad()
def compare(base, link, row):
    cache = {}
    dev = device(link)
    a = tapped(base, row, cache, dev)
    b = capture(link, [row], dev, extras=True)[1]
    fixed = tapped(link, row, cache, dev, True)
    result = []
    for i in range(len(a)):
        pairs = [
            [feature({}, i, q, aux).to(dev) for q in CHANNELS[2:]]
            for aux in (a, b, fixed)
        ]
        for label, j, k in [("natural", 1, 0), ("fixed", 2, 0), ("input", 1, 2)]:
            result.append(
                dict(
                    layer=i + 1,
                    mode=label,
                    **compensation(*(x - y for x, y in zip(pairs[j], pairs[k]))),
                )
            )
    return result


def endpoint_tables(model):
    return {
        "embedding": model.get_input_embeddings(),
        "lm_head": model.get_output_embeddings(),
    }


def relation(table, ids):
    x = F.normalize(table.weight[ids.to(table.weight.device)].float(), dim=1)
    return x @ x.T


@torch.no_grad()
def endpoints(models, ids):
    values = {}
    for name in endpoint_tables(models[0]):
        mats = [
            relation(endpoint_tables(model)[name], ids).cpu().double()
            for model in models
        ]
        for tag, i, j in [
            ("teacher_base", 0, 1),
            ("teacher_link", 0, 2),
            ("base_link", 1, 2),
        ]:
            a, b = mats[i], mats[j]

            def center(x):
                return x - x.mean(0) - x.mean(1, keepdim=True) + x.mean()

            values[tag + "_" + name] = dict(
                cka=float(
                    F.cosine_similarity(center(a).flatten(), center(b).flatten(), dim=0)
                ),
                rmse=float(
                    ((a - b).square().sum() / (len(ids) * (len(ids) - 1))).sqrt()
                ),
            )
    return values


def load(path, dev):
    model = load_model(path, dev)
    patch_model(model, chunk_tokens=256)
    for _, block in moe_blocks(model):
        block.gate.float()
    return model.eval().requires_grad_(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, default=ROOT / "adapter")
    parser.add_argument("--link50", type=Path, default=LINK)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--devices",
        nargs=4,
        default=["cuda:1", "cuda:2", "cuda:3", "cuda:4"],
        metavar=("TEACHER", "BASE", "LINK", "WORK"),
    )
    parser.add_argument(
        "--fit", type=int, default=0, help="0 uses all saved fit responses"
    )
    parser.add_argument("--val", type=int, default=0)
    parser.add_argument("--edges", type=int, default=8)
    parser.add_argument("--compare", type=int, default=64)
    parser.add_argument("--anchors", type=int, default=1024)
    parser.add_argument("--blocks", type=int, nargs="+", default=[1, 8, 16])
    parser.add_argument(
        "--batch", type=int, default=4, help="Responses per independent C batch"
    )
    parser.add_argument("--stages", nargs="+", choices=list("ABC"), default=list("BAC"))
    parser.add_argument(
        "--reuse", type=Path, help="A directory with a saved component adapter for C"
    )
    opt = parser.parse_args()
    if (
        min(opt.edges, opt.compare, opt.batch) < 1
        or opt.anchors < 2
        or min(opt.fit, opt.val) < 0
    ):
        parser.error("Invalid counts")
    info = json.loads((opt.adapter / "manifest.json").read_text())
    args = SimpleNamespace(**info["args"])
    args.teacher_device, args.student_device, ld, args.work_device = opt.devices
    rows = read_jsonl(opt.adapter / "sequences.jsonl")
    fit = [r for r in rows if r["split"] == "fit"][: opt.fit or None]
    val = [r for r in rows if r["split"] == "val"][: opt.val or None]
    if not fit or not val:
        raise ValueError("Missing calibration split")
    sample = random.Random(50).sample(val, len(val))
    short = [
        r for r in sample if len(r["ids"]) <= 256 and len(r["ids"]) - r["start"] <= 96
    ][: 2 * opt.batch]
    if "C" in opt.stages and len(short) < 2 * opt.batch:
        raise ValueError("Need more short val responses")
    opt.out.mkdir(parents=True, exist_ok=False)
    ident = {k: identity(getattr(args, k)) for k in ("student", "teacher")}
    if ident != info["identity"]:
        raise ValueError("Calibration checkpoint mismatch")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.student, trust_remote_code=True)
    check_same_vocab(
        tok, AutoTokenizer.from_pretrained(args.teacher, trust_remote_code=True)
    )
    vocab = torch.tensor(sorted(set(tok.get_vocab().values())))
    anchors = torch.tensor(
        random.Random(51).sample(
            sorted(set(vocab.tolist()) - set(tok.all_special_ids)), opt.anchors
        )
    )
    settings = dict(
        options=vars(opt),
        identity=ident,
        fit=len(fit),
        val=len(val),
        anchors=anchors.tolist(),
        C_ids=[r["id"] for r in short],
        B_ids=[r["id"] for r in sample[: opt.compare]],
        A_edge_ids=[r["id"] for r in sample[: opt.edges]],
    )
    save(opt.out / "settings.json", settings)
    print("Loading teacher and Run15", flush=True)
    teacher = load(args.teacher, args.teacher_device)
    base = load(args.student, args.student_device)

    def report(stage, obj):
        print(stage, json.dumps(obj, allow_nan=False), flush=True)
        with (opt.out / "results.md").open("a") as f:
            print(
                "## "
                + stage
                + "\n\n```json\n"
                + json.dumps(obj, indent=2, allow_nan=False)
                + "\n```\n",
                file=f,
            )

    if "B" in opt.stages:
        folder, digest = resolve_link(opt.link50, opt.download)
        check_same_vocab(
            tok, AutoTokenizer.from_pretrained(folder, trust_remote_code=True)
        )
        settings["link50_sha256"] = digest
        save(opt.out / "settings.json", settings)
        link = load(str(folder), ld)
        report("Token relations", endpoints([teacher, base, link], anchors))
        records = []
        for i, row in enumerate(sample[: opt.compare]):
            for entry in compare(base, link, row):
                emit(opt.out / "B.jsonl", dict(id=row["id"], **entry))
                records.append(entry)
            if i % 8 == 0:
                print("B", i, flush=True)

        def aggregate(rs):
            return {
                k: mean(r[k] for r in rs) for k in rs[0] if k not in ("layer", "mode")
            }

        summary = {}
        for mode in ("natural", "fixed", "input"):
            subset = [r for r in records if r["mode"] == mode]
            summary[mode] = aggregate(subset)
            save(
                opt.out / (mode + ".json"),
                [
                    aggregate([r for r in subset if r["layer"] == i + 1])
                    for i in range(len(blocks(base)))
                ],
            )
        report("B", summary)
        del link
    if "A" in opt.stages:
        print("A", len(fit), len(val), flush=True)
        data, stats = calibrate(base, teacher, fit, val, ident, args, signals=CHANNELS)
        save(opt.out / "plans.json", stats)
        torch.save(data, opt.out / "components.pt")
        report("A", alignment(base, teacher, data, stats, sample[: opt.edges], opt.out))
    if "C" in opt.stages:
        from probe_component_grad import gradients

        if "A" not in opt.stages:
            if not opt.reuse:
                parser.error("C requires A or --reuse")
            data = torch.load(
                opt.reuse / "components.pt", map_location="cpu", weights_only=True
            )
            if data["identity"] != ident or data["version"] != "component-probe-1":
                raise ValueError("Wrong component adapter")
        gradients(
            base,
            teacher,
            data,
            short,
            opt.blocks,
            vocab,
            anchors,
            opt.out,
            report,
            args.work_device,
        )


if __name__ == "__main__":
    main()
