"""D16–D19, full attention matrices and reversible whole-model updates."""

import argparse
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
import torch
from common import check_same_vocab, read_jsonl
from geometry import identity
from probe_components import load, device, save
from probe_channels import measure, projections, observe_step
from probe_whiten import GLOBAL, LOCAL, MIX, components, graphs, prepare
from probe_v03 import reference, select, tokens
from probe_step import virtual_step, score, paired_delta


def report(out, info, steps):
    lines = ["# D16–D19", ""]

    def table(title, cols, rows):
        lines.extend(
            [
                "",
                "## " + title,
                "",
                "| " + " | ".join(cols) + " |",
                "|" + "---|" * len(cols),
            ]
        )
        for row in rows:
            lines.append(
                "| "
                + " | ".join(
                    "—" if x is None else f"{x:.6g}" if isinstance(x, float) else str(x)
                    for x in row
                )
                + " |"
            )

    metrics = info["transfer"]
    cols = list(next(iter(metrics["all"].values()))["cos"])
    table(
        "D17 · full attention cosine",
        ["term", "norm", *cols],
        ([k, v["norm"], *v["cos"].values()] for k, v in metrics["all"].items()),
    )
    table(
        "D19 · mean test deltas",
        ["term", "changed %", "KL", "NLL"],
        (
            [
                k,
                v["changed_pct"],
                *[
                    mean(d[m][0] for d in v["delta"].values())
                    for m in ("forward_kl", "nll")
                ],
            ]
            for k, v in steps.items()
        ),
    )
    parts = info["channels"]

    def shares():
        for i in sorted({k[:2] for k in parts}):
            for q in metrics["all"]:
                a = [parts[i + "/" + k][q]["energy"] for k in "QKV"]
                yield [i, q, *[x / sum(a) if sum(a) else None for x in a]]

    table("D16 · QKV shares", ["layer", "term", "Q", "K", "V"], shares())
    table(
        "D16 · strongest channels (zero-based)",
        ["site", "term", "PR", "head", "input", "output", "top 0.1%"],
        (
            [
                k,
                q,
                v["pr"],
                *[v.get(m, [(None,)])[0][0] for m in ("heads", "inputs", "outputs")],
                v.get("top_001"),
            ]
            for k, terms in parts.items()
            for q, v in terms.items()
        ),
    )
    table(
        "D18 · PR",
        ["term", "site", "gradient", "master delta", "model delta"],
        (
            [q, k, *[v[m]["pr"] for m in ("grad", "adam", "bf16")]]
            for q, s in steps.items()
            for k, v in s["sites"].items()
        ),
    )
    table(
        "D18 · cumulative energy",
        ["term", "site", "stage", "E1", "E4", "E16", "E64"],
        (
            [q, k, stage, *data.get("cumulative", [None] * 4)]
            for q, s in steps.items()
            for k, v in s["sites"].items()
            for stage, data in v.items()
        ),
    )
    table(
        "D19 · paired bootstrap",
        ["term", "domain", "metric", "delta", "low", "high"],
        (
            [q, d, m, *vals]
            for q, s in steps.items()
            for d, v in s["delta"].items()
            for m, vals in v.items()
        ),
    )
    for grp, g in metrics.items():
        if grp != "all":
            table(
                "D17 · " + grp,
                ["term", "norm", *cols],
                ([k, v["norm"], *v["cos"].values()] for k, v in g.items()),
            )
    (out / "results.md").write_text("\n".join(lines) + "\n")


def run(models, refs, vocabs, edges, transforms, rows, domains, tests, specs, args):
    info = measure(
        models, refs, vocabs, edges, transforms, rows, domains, specs, args.work
    )
    save(args.out / "full.json", info)
    report(args.out, info, {})
    base = score(models, refs, vocabs, edges, tests)
    save(args.out / "baseline.json", base)
    batch = rows[: args.batch]
    n = sum(len(tokens(r)) for r in batch)
    steps = {}

    def update(names):
        for r in batch:
            for obj in graphs(models, refs, vocabs, r, edges, transforms, names):
                (sum(obj.values()) / (len(names) * n)).backward()
                del obj

    for q in (*GLOBAL, *LOCAL, *MIX):
        print("D18–19", q, flush=True)
        sites = {}
        with virtual_step(
            models[0],
            lambda: update(components(q)),
            args.lr,
            observe_step(specs, sites, args.work),
        ) as meta:
            after = score(models, refs, vocabs, edges, tests)
        steps[q] = dict(
            **meta, sites=sites, scores=after, delta=paired_delta(base, after)
        )
        save(args.out / "steps.json", steps)
        report(args.out, info, steps)
    print("Done", args.out / "results.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d12", required=True, type=Path)
    parser.add_argument("--d9", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--devices",
        nargs=2,
        default=["cuda:1", "cuda:2"],
        metavar=("TEACHER", "STUDENT"),
    )
    parser.add_argument("--work", default="cuda:3")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--ridge", type=float, default=0.1)
    args = parser.parse_args()
    prior = json.loads((args.d12 / "settings.json").read_text())
    args.d9 = args.d9 or Path(prior["args"]["d9"])
    setting = json.loads((args.d9 / "settings.json").read_text())
    opt = SimpleNamespace(**setting["options"])
    edges = prior["edges"]
    if (
        edges != json.loads((args.d9 / "plans.json").read_text())
        or prior["source"] != setting["splits"]["val"]
    ):
        raise ValueError("D9/D12 mismatch")
    if (
        not 0 < args.batch <= opt.responses
        or not 0 < args.lr < 1
        or not 0 < args.ridge < 1e6
    ):
        parser.error("Invalid sizes")
    adapter = Path(opt.adapter)
    paths = json.loads((adapter / "manifest.json").read_text())["args"]
    paths = [paths[k] for k in ("student", "teacher")]
    for k, p in zip(("student", "teacher"), paths):
        if identity(p) != setting["identity"][k]:
            raise ValueError(k + " mismatch")
    groups = select(read_jsonl(adapter / "sequences.jsonl"), opt)
    for k, g in zip(("means", "anchors", "plan", "val"), groups):
        if [r["id"] for r in g] != setting["splits"][k]:
            raise ValueError("D9 split mismatch")
    from transformers import AutoTokenizer

    ts = [AutoTokenizer.from_pretrained(p, trust_remote_code=True) for p in paths]
    check_same_vocab(*ts)
    torch.manual_seed(opt.seed)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    args.out.mkdir(parents=True, exist_ok=False)
    save(
        args.out / "settings.json",
        dict(options=vars(args), protocol=prior, mixtures=MIX),
    )
    models = [load(p, d) for p, d in zip(paths, reversed(args.devices))]
    specs = projections(models[0], prior["blocks"])
    vocabs = [
        torch.tensor(sorted(set(ts[0].get_vocab().values())), device=device(m))
        for m in models
    ]
    ref = json.loads((args.d9 / "references.json").read_text())
    refs = [reference(m, *groups[:2], ref["keys"], ref["indices"], opt) for m in models]
    uniform = {k: list(range(len(edges["raw"]))) for k in LOCAL[:2]}
    transforms = [
        prepare(m, f, *groups[:2], ref["indices"], plan, args.work, args.ridge)
        for m, f, plan in zip(models, refs, (uniform, edges))
    ]
    domains = {d: v for d, v in prior["domains"].items() if d.startswith("dev/")}
    run(
        models,
        refs,
        vocabs,
        edges,
        transforms,
        groups[-1],
        domains,
        prior["tests"],
        specs,
        args,
    )


if __name__ == "__main__":
    main()
