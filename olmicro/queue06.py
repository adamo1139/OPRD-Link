"""Launch a single Link v0.6 experiment."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from ablate51 import results
from night48 import paired, read


def compare(paths):
    rows = {}
    values = {}
    ids = read(paths["a"] / "args.json")["dolma_eval_ids"]
    for key, path in paths.items():
        if read(path / "args.json")["dolma_eval_ids"] != ids:
            raise ValueError(f"Different Dolma holdout in {path}")
        r, values[key] = results(path)[50]
        rows[key] = dict(
            run=str(path),
            dolma=r["dolma_nll"],
            wiki=r["eval_nll"],
            gap=r["dolma_gap_closed_pct"],
        )
    diffs = {
        f"{x}_minus_{y}": paired(values[x], values[y])
        for x, y in (("a", "b"), ("c", "d52"), ("a", "c"), ("b", "d52"), ("d55", "c"))
        if x in values and y in values
    }
    if set(values) == {"a", "b", "c", "d52"}:

        def diff(x, y):
            return [a - b for a, b in zip(values[x], values[y], strict=True)]

        diffs["interaction"] = paired(diff("a", "b"), diff("c", "d52"))
    return dict(step=50, metrics=rows, paired_dolma=diffs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        choices=[
            "diagonal",
            "long",
            "b",
            "c",
            "bc",
            "d55-c",
            "d55-long",
            "d56-a",
            "d56-b",
            "d56-c",
            "d56-bc",
            "d58",
            "d57",
            "d57-b",
            "d57-channels",
        ],
    )
    parser.add_argument("--anchor-source", type=Path)
    args = parser.parse_args()
    runs = Path(os.environ["OL_ROOT"]) / "datadecide-300m/runs"
    free = shutil.disk_usage(runs).free / 2**30
    print("Available GiB", free, flush=True)
    if free < (2 if args.mode in ("d55-c", "d57-b", "d57-channels") else 4):
        raise RuntimeError("Insufficient disk space for exports and logs")

    def run(mode, *args):
        name = (
            mode
            if mode == "d58" or mode.startswith(("d55-", "d56-", "d57-"))
            else "d54-" + mode
        )
        pattern = f"link06-{name}-*/summary.json"
        old = set(runs.glob(pattern))
        subprocess.run(["bash", "run.sh", "_" + name, *args], check=True)
        (path,) = set(runs.glob(pattern)) - old
        return path.parent

    if args.mode == "d58":
        out = run("d58")
        print(read(out / "summary.json"), out / "summary.json", flush=True)
        return
    if args.mode.startswith("d57"):
        refs = {"d56_b": runs / "link06-d56-b-20261231-170128"}
        if args.mode == "d57-channels":
            prior = sorted(runs.glob("link06-d57-b-*/summary.json"))
            if not prior:
                parser.error("Run d57-b first")
            refs["cross"] = prior[-1].parent
        for mode in ("d57-b", "d57-channels") if args.mode == "d57" else (args.mode,):
            baselines = {name: results(path) for name, path in refs.items()}
            out = run(mode)
            cfg = read(out / "args.json")
            for path in refs.values():
                other = read(path / "args.json")
                if any(
                    cfg[k] != other[k]
                    for k in (
                        "pair",
                        "train_sha256",
                        "dolma_eval_ids",
                        "seed",
                        "batch",
                        "prefix",
                        "response",
                        "lr",
                    )
                ) or read(path / "prompt_ids.json") != read(out / "prompt_ids.json"):
                    raise ValueError(f"Incompatible reference {path}")
            report = {}
            for step, (row, windows) in results(out).items():
                item = dict(
                    dolma=row["dolma_nll"],
                    gap=row["dolma_gap_closed_pct"],
                    wiki=row["eval_nll"],
                )
                for name, baseline in baselines.items():
                    prev, ref = baseline[step]
                    item["dolma_minus_" + name] = paired(windows, ref)
                    item["wiki_minus_" + name] = row["eval_nll"] - prev["eval_nll"]
                report[step] = item
            dest = out / "comparison.json"
            dest.write_text(
                json.dumps(
                    dict(references={k: str(v) for k, v in refs.items()}, steps=report),
                    indent=2,
                    allow_nan=False,
                )
            )
            print(json.dumps(report, indent=2), dest, flush=True)
            refs["cross"] = out
        return
    if args.mode == "diagonal":
        if args.anchor_source:
            parser.error("--anchor-source requires d54-b, d54-c, d54-bc or d54-long")
        print(run("diagonal") / "summary.json")
        return

    if args.mode == "d56-bc":
        for variant in ("d56-b", "d56-c"):
            subprocess.run([sys.executable, __file__, variant], check=True)
        return
    if args.mode in ("d56-a", "d56-b", "d56-c"):
        source = runs / "link06-d55-c-20261231-030710"
        control = runs / "link06-d55-long-20261231-035712"
        baseline = results(control)
        options = ["--anchor-source", str(source)]
        if args.mode != "d56-a":
            options.extend(["--ranking-source", str(source)])
        out = run(args.mode, *options)
        if (
            read(out / "args.json")["dolma_eval_ids"]
            != read(control / "args.json")["dolma_eval_ids"]
        ):
            raise ValueError("Different Dolma holdouts")
        report = {}
        for step, (row, windows) in results(out).items():
            if step not in baseline:
                continue
            prev, ref = baseline[step]
            report[step] = dict(
                dolma=row["dolma_nll"],
                gap=row["dolma_gap_closed_pct"],
                wiki=row["eval_nll"],
                wiki_minus_d55=row["eval_nll"] - prev["eval_nll"],
                dolma_minus_d55=paired(windows, ref),
            )
        (out / "comparison.json").write_text(
            json.dumps(report, indent=2, allow_nan=False)
        )
        print(json.dumps(report, indent=2), out / "comparison.json", flush=True)
        return
    if args.mode == "d55-long":
        source = runs / "link06-d55-c-20261231-030710"
        if args.anchor_source or read(source / "summary.json")["step"] != 50:
            parser.error("D55-long uses the original D55-C pilot")
        for file in ("ranking.json", "anchors.pt", "pca.sha256"):
            if not (source / file).is_file():
                parser.error(f"Missing {source / file}")
        print("Reusing D55-C calibration", source, flush=True)
        out = run(
            "d55-long", "--anchor-source", str(source), "--ranking-source", str(source)
        )
        print(read(out / "summary.json"), out / "summary.json", flush=True)
        return
    pilot = args.anchor_source
    if args.mode == "d55-c":
        control = runs / "link06-d54-c-20261231-025555"
        cfg = read(control / "args.json")
        pilot = Path(cfg["anchor_source"])
        if args.anchor_source or cfg["link06"] != "c" or 50 not in results(control):
            parser.error("D55-C uses the original D54-C control and its anchor source")
    if pilot is None:
        candidates = sorted(runs.glob("link06-d54-diagonal-*/summary.json"))
        if not candidates:
            parser.error("Run d54-diagonal first")
        pilot = candidates[-1].parent
    if (
        read(pilot / "summary.json")["step"] != 50
        or not (pilot / "anchors.pt").is_file()
    ):
        parser.error(f"Incomplete diagonal run: {pilot}")
    print("Using anchors from", pilot, flush=True)
    if args.mode == "d55-c":
        out = run("d55-c", "--anchor-source", str(pilot))
        report = compare({"a": pilot, "c": control, "d55": out})
        dest = out / "comparison.json"
        dest.write_text(json.dumps(report, indent=2, allow_nan=False))
        print(json.dumps(report, indent=2), dest, flush=True)
        return
    if args.mode in ("b", "c", "bc"):
        paths = {"a": pilot}
        ref = runs / "ablation-d52-20261231-000320/summary.json"
        if ref.is_file():
            d52 = Path(read(ref)["pca-random"]["run"])
            if (d52 / "windows.jsonl").is_file():
                paths["d52"] = d52
        for mode in args.mode:
            paths[mode] = run(mode, "--anchor-source", str(pilot))
        report = compare(paths)
        dest = paths[args.mode[-1]] / "comparison.json"
        dest.write_text(json.dumps(report, indent=2, allow_nan=False))
        print(json.dumps(report, indent=2), dest, flush=True)
        return
    long = run("long", "--anchor-source", str(pilot))
    summary = read(long / "summary.json")
    ev = results(long)
    summary["diagonal"] = str(pilot)
    if 50 in ev:
        summary["ucka_minus_diagonal_50"] = paired(ev[50][1], results(pilot)[50][1])
        ref = runs / "ablation-d52-20261231-000320/summary.json"
        if ref.is_file():
            d52 = Path(read(ref)["pca-random"]["run"])
            if (d52 / "windows.jsonl").exists() and read(d52 / "args.json")[
                "dolma_eval_ids"
            ] == read(long / "args.json")["dolma_eval_ids"]:
                summary["ucka_minus_d52d_50"] = paired(ev[50][1], results(d52)[50][1])
    (long / "comparison.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)
    )
    print(summary, long / "comparison.json", flush=True)


if __name__ == "__main__":
    main()
