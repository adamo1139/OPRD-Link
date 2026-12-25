"""D12–D15. Reuse D9 splits and boundaries, no checkpoint writes."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from common import check_same_vocab, read_jsonl
from geometry import identity
from probe_components import load, device, save
from probe_domains import additional
from probe_noise import sample_coordinates
from probe_objectives import GRAMS, WINDOWS, teacher_data, losses, tokens
from probe_spectrum import collect, spectrum, OOD
from probe_step import score, step
from probe_v03 import reference, select, analyze, blocks
from probe_weights import matrices


def rank_terms(analysis, domains):
    groups = [v for k, v in analysis.items() if k.endswith("/block")]
    ranking = {}
    for q in groups[0]["metrics"]:
        if q in ("power", "top16"):
            continue
        vals = [
            g["transfer"][d][q][metric]
            for g in groups
            for d in domains
            if d.startswith("dev/")
            for metric in OOD
        ]
        if vals and all(v is not None for v in vals):
            ranking[q] = sum(vals) / len(vals)
    return dict(sorted(ranking.items(), key=lambda x: -x[1]))


def report(out, results, spec, ranking, steps):
    lines = [
        "# D12–D15",
        "",
        "## D15 · Δ względem Run15, średnia i przedział bootstrap 95%",
        "",
    ]
    for k, v in steps.items():
        lines.append(f"- {k} · {v['changed_pct']:.4f}% zmienionych parametrów")
        for d, values in v["delta"].items():
            lines.append(
                "  - "
                + d
                + " "
                + " ".join(
                    f"{m} {a:+.6f} [{b:+.6f}, {c:+.6f}]"
                    for m, (a, b, c) in values.items()
                )
            )
    lines += ["", "## D13–D14 · ranking dev", "", str(ranking), ""]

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
                    "—" if x is None else f"{x:.5g}" if isinstance(x, float) else str(x)
                    for x in row
                )
                + " |"
            )

    for group, g in results.items():
        domains = list(g["transfer"])
        table(
            "D13–D14 · " + group,
            ["term", "norm", "GNS", "cos power", "B16"]
            + [d + " " + m for d in domains for m in OOD],
            (
                [
                    q,
                    row["norm"],
                    row["gns"],
                    row["cos_power"],
                    (row["stability"].get(16) or {}).get("mean"),
                ]
                + [g["transfer"][d][q][m] for d in domains for m in OOD]
                for q, row in g["metrics"].items()
            ),
        )
    table(
        "D12 · widmo",
        ["matrix", "PR", "max coord", "top 0.1%", "E1", "E4", "E16", "E64"],
        (
            [k, v["pr"], v["max_coord"], v["top_001"], *v["energy"].values()]
            for k, v in spec["matrices"].items()
        ),
    )
    table(
        "D12 · transfer",
        [
            "group",
            "term",
            "removed",
            "domain",
            "metric",
            "remaining",
            "full",
            "sketch k=0",
        ],
        (r.values() for r in spec["transfer"]),
    )
    (out / "results.md").write_text("\n".join(lines) + "\n")


def run(models, refs, vocabs, edges, rows, domains, tests, opt, args):
    s = models[0]
    full = defaultdict(dict)
    samples = []
    sums = {}
    with ExitStack() as stack:
        params = {
            (i - 1, k): p
            for i in opt.blocks
            for k, p in stack.enter_context(matrices(blocks(s)[i - 1])).items()
        }
        coords = sample_coordinates(params, opt.coordinates, opt.seed + 2)
        names = (*WINDOWS, *GRAMS, "power", "top16")
        for j, r in enumerate(rows):
            data = teacher_data(models, refs, vocabs, r, edges, names)
            labels = []
            chunks = []
            for w in (0, 4, 2, 1):
                obj = losses(s, refs[0], vocabs[0], r, data, WINDOWS if w else names, w)
                if w:
                    obj = {f"{k}@{w}": v for k, v in obj.items()}
                labels.extend(obj)
                chunks.append(collect(obj, params, coords, full))
                del obj
            samples.append({k: torch.cat([c[k] for c in chunks]) for k in params})
            del data
            if j % 4 == 0:
                print("D12–14", j + 1, len(rows), flush=True)
        for d, examples in domains.items():
            print(d, len(examples), flush=True)
            for r in examples:
                data = teacher_data(models, refs, vocabs, r, edges, OOD)
                obj = losses(s, refs[0], vocabs[0], r, data, OOD)
                grad = collect(obj, params, coords, full, d)
                if d not in sums:
                    sums[d] = grad
                else:
                    for k, v in grad.items():
                        sums[d][k] += v
                del data, obj
    results = analyze(
        samples, [len(tokens(r)) for r in rows], labels, sums, device(s), opt.seed + 3
    )
    del samples
    ranking = rank_terms(results, domains)
    save(
        args.out / "gradients.json",
        dict(labels=labels, groups=results, ranking=ranking),
    )
    spec = spectrum(full, args.svd_device, domains, results)
    save(args.out / "spectrum.json", spec)
    del full
    steps = {}
    report(args.out, results, spec, ranking, steps)
    chosen = [
        next(q for q in ranking if q in GRAMS),
        next(q for q in ranking if q not in GRAMS),
    ]
    print("D15", chosen, flush=True)
    base = score(models, refs, vocabs, edges, tests)
    save(args.out / "baseline.json", base)
    jobs = {"power": {"power": 1}}
    for q in chosen:
        jobs[q] = {q: 1}
        jobs[q + "+power"] = {q: args.weight, "power": 1}
    for key, terms in jobs.items():
        print("D15", key, flush=True)
        steps[key] = step(
            models, refs, vocabs, edges, rows[: args.batch], tests, base, terms, args.lr
        )
        save(args.out / "steps.json", steps)
        report(args.out, results, spec, ranking, steps)
    print("Done", args.out / "results.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d9", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--devices",
        nargs=2,
        default=["cuda:1", "cuda:2"],
        metavar=("TEACHER", "STUDENT"),
    )
    parser.add_argument("--svd-device", default="cuda:3")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--weight", type=float, default=0.1)
    args = parser.parse_args()

    def read(name):
        return json.loads((args.d9 / name).read_text())

    settings = read("settings.json")
    edges = read("plans.json")
    ref = read("references.json")
    opt = SimpleNamespace(**settings["options"])
    # Append to preserve the D9 coordinate RNG stream for the original blocks.
    if 5 not in opt.blocks:
        opt.blocks.append(5)
    if not 0 < args.batch <= opt.responses or not args.lr > 0 or not args.weight > 0:
        parser.error("Invalid step settings")
    adapter = Path(opt.adapter)
    info = json.loads((adapter / "manifest.json").read_text())
    paths = [info["args"][k] for k in ("student", "teacher")]
    for role, path in zip(("student", "teacher"), paths):
        if identity(path) != settings["identity"][role]:
            raise ValueError(role + " mismatch")
    groups = select(read_jsonl(adapter / "sequences.jsonl"), opt)
    for k, g in zip(("means", "anchors", "plan", "val"), groups):
        if [r["id"] for r in g] != settings["splits"][k]:
            raise ValueError("D9 split mismatch")
    from transformers import AutoTokenizer

    ts = [AutoTokenizer.from_pretrained(p, trust_remote_code=True) for p in paths]
    check_same_vocab(*ts)
    domains = defaultdict(list)
    tests = defaultdict(list)
    for d, _, r in settings["tasks"]:
        domains["original/" + d].append(r)
    seen = {
        tuple(r["ids"][: r["start"]])
        for rows in [*domains.values(), *groups]
        for r in rows
    }
    for split, d, r in additional(ts[0]):
        prompt = tuple(r["ids"][: r["start"]])
        if prompt in seen:
            raise ValueError("Overlapping prompt")
        seen.add(prompt)
        if split == "dev":
            domains["dev/" + d].append(r)
        else:
            tests[d].append(r)
    args.out.mkdir(parents=True, exist_ok=False)
    save(
        args.out / "settings.json",
        dict(
            args=vars(args),
            blocks=opt.blocks,
            domains=domains,
            tests=tests,
            source=settings["splits"]["val"],
            edges=edges,
        ),
    )
    torch.manual_seed(opt.seed)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    models = [load(p, d) for p, d in zip(paths, reversed(args.devices))]
    vocabs = [
        torch.tensor(sorted(set(ts[0].get_vocab().values())), device=device(m))
        for m in models
    ]
    refs = [reference(m, *groups[:2], ref["keys"], ref["indices"], opt) for m in models]
    run(models, refs, vocabs, edges, groups[-1], domains, tests, opt, args)


if __name__ == "__main__":
    main()
