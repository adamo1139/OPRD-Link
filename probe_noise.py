"""D8. Reuse per-response gradient coordinates across disjoint batch comparisons."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import random
import torch

from common import check_same_vocab, read_jsonl
from features import blocks
from geometry import identity, file_hash
from probe_components import ROOT, load, device, mapped, projected, save
from probe_component_grad import OBJECTIVES, group, objectives, describe
from probe_link import logits_at
from probe_weights import matrices


def sample_coordinates(params, count, seed):
    rng = random.Random(seed)
    coords = {}
    for k, p in params.items():
        n = p.numel()
        idx = sorted(rng.sample(range(n), min(count, n)))
        coords[k] = torch.tensor(idx, device=p.device)
    return coords


def sketch(base, sl, row, targets, p, vocab, params, coords):
    # All global objectives share one graph. Local losses must use only
    # their own module's parameters, even with multiple live decoder blocks.
    layers = sorted({i for i, k in params})
    losses, local = objectives(
        base, sl, row, targets, p, vocab, min(layers), local_layers=layers
    )
    jobs = [(q, losses[q], list(params)) for q in OBJECTIVES[:5]]
    for i in layers:
        for q in OBJECTIVES[5:]:
            keys = [
                (j, k)
                for j, k in params
                if j == i and (group(k) == "attention") == (q == "local_attention")
            ]
            jobs.append((q, local[i, q], keys))
    result = {
        k: torch.zeros(len(OBJECTIVES), len(idx), device=idx.device)
        for k, idx in coords.items()
    }
    for j, (q, loss, keys) in enumerate(jobs):
        grads = torch.autograd.grad(
            loss,
            [params[k] for k in keys],
            allow_unused=True,
            retain_graph=j + 1 < len(jobs),
        )
        for key, g in zip(keys, grads):
            if g is not None:
                idx = coords[key]
                result[key][OBJECTIVES.index(q)] = (
                    g.flatten().index_select(0, idx).float()
                    * (g.numel() / idx.numel()) ** 0.5
                )
        del grads, g
    return {k: x.cpu() for k, x in result.items()}


def response(base, teacher, sl, tl, r, vocab, params, coords):
    row = dict(ids=r["ids"], start=r["start"])
    dev = device(base)
    with torch.no_grad():
        y, last = projected(teacher, tl, row)
        logits = logits_at(teacher, last, range(row["start"], len(row["ids"])))
        p = logits.to(dev).index_select(1, vocab)
        targets = {q: v.to(dev) for q, v in y.items()}
    return sketch(base, sl, row, targets, p, vocab, params, coords)


def gram_groups(samples, dev):
    totals = {}
    for key in samples[0]:
        layer, k = key
        x = torch.stack([r[key] for r in samples]).flatten(0, 1).to(dev)
        val = (x @ x.T).cpu().double()
        for name in (group(k), "block"):
            ident = (layer + 1, name)
            totals[ident] = totals.get(ident, 0) + val
    return totals


def noise(g, lengths):
    # g_ij = dot(sum_grad_i, sum_grad_j). Use disjoint pairs to estimate
    # squared population mean without the diagonal self-noise term.
    n = len(lengths)
    scale = lengths.mean().square()
    signal = (g.sum() - g.trace()) / (n * (n - 1) * scale)
    weights = lengths / lengths.sum()
    variance = (
        g.trace() - 2 * weights @ g.sum(1) + weights.square().sum() * g.sum()
    ) / ((n - 1) * scale)
    return dict(
        signal=float(signal),
        noise=max(0.0, float(variance)),
        gns=float(variance.clamp_min(0) / signal) if signal > 0 else None,
    )


def paired(g, perms, b):
    # Each shuffle partitions responses without replacement within pairs.
    pairs = perms[:, : perms.size(1) // (2 * b) * (2 * b)].reshape(-1, 2, b)

    def dot(i, j):
        return g[pairs[:, i, :, None], pairs[:, j, None, :]].sum((1, 2))

    den = (dot(0, 0).clamp_min(0) * dot(1, 1).clamp_min(0)).sqrt()
    val = (dot(0, 1) / den)[den > 0].clamp(-1, 1)
    if not len(val):
        return None
    return dict(
        mean=float(val.mean()),
        p10=float(val.quantile(0.1)),
        p90=float(val.quantile(0.9)),
        pairs=len(val),
    )


def stats(gram, lengths, perms, sizes):
    if not torch.isfinite(gram).all():
        raise ValueError("Nonfinite gradient Gram")
    n = len(lengths)
    full = gram.reshape(n, len(OBJECTIVES), n, len(OBJECTIVES))
    result = dict(
        labels=OBJECTIVES,
        pooled=describe(full.sum((0, 2)) / lengths.sum().square()),
        objectives={},
    )
    for j, q in enumerate(OBJECTIVES):
        g = full[:, j, :, j]
        if g.trace() > 0:
            result["objectives"][q] = dict(
                **noise(g, lengths), batches={b: paired(g, perms, b) for b in sizes}
            )
    return result


def analyze(samples, lengths, dev, repeats, seed, out):
    rng = torch.Generator().manual_seed(seed)
    n = len(samples)
    sizes = [2**i for i in range(7) if 2 ** (i + 1) <= n]
    perms = torch.stack([torch.randperm(n, generator=rng) for _ in range(repeats)])
    lengths = torch.tensor(lengths, dtype=torch.float64)
    results = {}
    lines = [
        "# D8",
        "",
        f"{n} responses, {int(lengths.sum())} tokens, {repeats} partitions.",
        "",
        "| Group | Objective | GNS | " + " | ".join(map(str, sizes)) + " |",
        "|---|---|" + "---:|" * (len(sizes) + 1),
    ]

    def fmt(x):
        return "—" if x is None else f"{x:.4g}"

    for (layer, label), gram in sorted(gram_groups(samples, dev).items()):
        key = f"{layer:02d}/{label}"
        row = stats(gram, lengths, perms, sizes)
        results[key] = row
        for q, m in row["objectives"].items():
            values = [m["gns"]] + [
                v["mean"] if v else None for v in m["batches"].values()
            ]
            lines.append(f"| {key} | {q} | " + " | ".join(map(fmt, values)) + " |")
    for key, row in results.items():
        labels = row["labels"]
        lines.extend(
            [
                "",
                "## " + key + " pooled cosine",
                "",
                "| Objective | " + " | ".join(labels) + " |",
                "|---|" + "---:|" * len(labels),
            ]
        )
        for label, cos in zip(labels, row["pooled"]["cos"]):
            lines.append("| " + label + " | " + " | ".join(map(fmt, cos)) + " |")
    save(out / "noise.json", results)
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines).split("## ")[0], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, default=ROOT / "adapter")
    parser.add_argument("--reuse", type=Path, required=True, help="D7 directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--devices", nargs=2, default=["cuda:1", "cuda:2"])
    parser.add_argument("--blocks", type=int, nargs="+", default=[1, 8, 16])
    parser.add_argument("--responses", type=int, default=128)
    parser.add_argument(
        "--coordinates",
        type=int,
        default=8192,
        help="Maximum sampled entries per matrix",
    )
    parser.add_argument("--repeats", type=int, default=16)
    parser.add_argument("--seed", type=int, default=81)
    opt = parser.parse_args()
    if (
        min(opt.coordinates, opt.repeats) < 1
        or opt.responses < 2
        or len(set(opt.blocks)) != len(opt.blocks)
    ):
        parser.error("Check counts and block list")
    info = json.loads((opt.adapter / "manifest.json").read_text())
    path = opt.reuse / "components.pt"
    data = torch.load(path, map_location="cpu", weights_only=True)
    locations = {k: info["args"][k] for k in ("student", "teacher")}
    if (
        data["version"] != "component-probe-1"
        or data["identity"] != info["identity"]
        or any(identity(p) != data["identity"][k] for k, p in locations.items())
    ):
        raise ValueError("Expected D7 and matching model identities")
    val = [
        r for r in read_jsonl(opt.adapter / "sequences.jsonl") if r["split"] == "val"
    ]
    rows = random.Random(opt.seed).sample(val, opt.responses)
    lengths = [len(r["ids"]) - r["start"] for r in rows]
    from transformers import AutoTokenizer

    ts = [
        AutoTokenizer.from_pretrained(p, trust_remote_code=True)
        for p in locations.values()
    ]
    check_same_vocab(*ts)
    td, sd = opt.devices
    vocab = torch.tensor(sorted(set(ts[0].get_vocab().values())), device=sd)
    opt.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.set_float32_matmul_precision("highest")
    teacher = load(locations["teacher"], td)
    base = load(locations["student"], sd)
    sl, tl = mapped(data, "student", sd), mapped(data, "teacher", td)
    if min(opt.blocks) < 1 or max(opt.blocks) > len(blocks(base)):
        parser.error("Invalid block")
    samples = []
    with ExitStack() as stack:
        params = {
            (i - 1, k): p
            for i in opt.blocks
            for k, p in stack.enter_context(matrices(blocks(base)[i - 1])).items()
        }
        coords = sample_coordinates(params, opt.coordinates, opt.seed + 1)
        mb = (
            sum(v.numel() for v in coords.values())
            * len(OBJECTIVES)
            * len(rows)
            * 4
            / 2**20
        )
        print(f"CPU sketches {mb:.1f} MiB", flush=True)
        save(
            opt.out / "settings.json",
            dict(
                options=vars(opt),
                ids=[r["id"] for r in rows],
                lengths=lengths,
                identity=data["identity"],
                components=file_hash(path),
                sample_mib=mb,
            ),
        )
        for j, r in enumerate(rows, 1):
            samples.append(response(base, teacher, sl, tl, r, vocab, params, coords))
            if j % 8 == 0 or j == 1:
                print(f"D8 {j}/{len(rows)}", flush=True)
    analyze(samples, lengths, sd, opt.repeats, opt.seed + 2, opt.out)


if __name__ == "__main__":
    main()
