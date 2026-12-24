"""Measure the geometry of exported weights along Run15 -> Link -> recovery."""

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open


def index_weights(folder, stack):
    result = {}
    for file in sorted(folder.glob("*.safetensors")):
        handle = stack.enter_context(safe_open(file, framework="pt", device="cpu"))
        for key in handle.keys():
            if key in result:
                raise ValueError(f"{folder}: duplicate {key}")
            result[key] = handle
    if not result:
        raise FileNotFoundError(f"No safetensors in {folder}")
    idx = folder / "model.safetensors.index.json"
    if idx.exists() and set(json.loads(idx.read_text())["weight_map"]) != result.keys():
        raise ValueError(f"Incomplete or unexpected shards in {folder}")
    return result


def groups(key):
    yield "all"
    match = re.search(r"\.layers\.(\d+)\.", key)
    if match:
        yield f"block/{int(match[1]) + 1:02d}"
    for part, label in [
        (".mlp.gate.", "routers"),
        (".shared_expert", "shared_experts"),
        (".experts.", "routed_experts"),
        ("lm_head.", "lm_head"),
        ("model.norm.", "final_norm"),
        ("embed", "embeddings"),
        ("norm", "block_norms"),
        ("attn", "attention"),
        ("attention", "attention"),
        (".mlp.", "dense_mlp"),
    ]:
        if part in key:
            yield "part/" + label
            break
    else:
        yield "part/other"


def stats(a, b, c):
    # Chunk large matrices, including embeddings. Accumulate in FP64.
    totals = Counter()
    for x, y, z in zip(*(w.reshape(-1).split(1 << 20) for w in (a, b, c))):
        x, y, z = x.double(), y.double(), z.double()
        d, e = y - x, z - y

        def dot(u, v):
            return torch.dot(u, v).item()

        totals.update(
            dict(
                n=x.numel(),
                aa=dot(x, x),
                bb=dot(y, y),
                cc=dot(z, z),
                ab=dot(x, y),
                ac=dot(x, z),
                bc=dot(y, z),
                dd=dot(d, d),
                ee=dot(e, e),
                ff=dot(z - x, z - x),
                de=dot(d, e),
                changed=(x != z).sum().item(),
            )
        )
    if not all(map(math.isfinite, totals.values())):
        raise ValueError("Non-finite weights")
    return totals


def metrics(s):
    def ratio(x, y):
        return x / y if y else None

    def cos(i, j):
        return ratio(s[i + j], math.sqrt(s[i + i] * s[j + j]))

    def rel(k):
        return ratio(100 * math.sqrt(s[k]), math.sqrt(s["aa"]))

    return dict(
        params=s["n"],
        cos_base_link=cos("a", "b"),
        cos_base_final=cos("a", "c"),
        cos_link_final=cos("b", "c"),
        link_pct=rel("dd"),
        final_pct=rel("ff"),
        recovery_pct=rel("ee"),
        cos_updates=cos("d", "e"),
        retained=ratio(s["dd"] + s["de"], s["dd"]),
        changed_pct=ratio(100 * s["changed"], s["n"]),
    )


def compare(base, link, final):
    sums = defaultdict(Counter)
    rows = {}
    with ExitStack() as stack:
        maps = [index_weights(p, stack) for p in (base, link, final)]
        for p, m in zip((link, final), maps[1:]):
            diff = maps[0].keys() ^ m.keys()
            if diff:
                raise ValueError(f"{p}: mismatched keys {sorted(diff)[:5]}")
        for key in sorted(maps[0]):
            weights = [m[key].get_tensor(key) for m in maps]
            if len({w.shape for w in weights}) != 1:
                raise ValueError(f"{key}: shape mismatch")
            values = stats(*weights)
            rows[key] = metrics(values)
            for group in groups(key):
                sums[group].update(values)
    return {k: metrics(sums[k]) for k in sorted(sums)}, rows


def parent(checkpoint, objective):
    if not (checkpoint / "checkpoint_complete").is_file():
        raise ValueError(f"Incomplete checkpoint: {checkpoint}")
    args = json.loads((checkpoint.parent / "args.json").read_text())
    # Original Link-only trainer predates the objective flag.
    mode = args.get(
        "objective", "link" if args.get("link") and args.get("link_digest") else None
    )
    if mode != objective:
        raise ValueError(f"Expected {objective} in {checkpoint.parent}")
    return Path(args["student"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("final", type=Path, help="Completed PowerOPD step directory")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    final = args.final.resolve()
    link = parent(final, "poweropd")
    base = parent(link, "link")
    print(f"Run15 {base}\nLink  {link}\nFinal {final}", flush=True)
    summary, rows = compare(base, link, final)
    for label, data in (("groups", summary), ("tensors", rows)):
        path = final.parent / f"{final.name}_weights_{label}.csv"
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=["name", *summary["all"]])
            writer.writeheader()
            for name, row in data.items():
                writer.writerow(dict(name=name, **row))
        print(path)
    cols = [
        "cos_base_link",
        "cos_base_final",
        "link_pct",
        "final_pct",
        "cos_updates",
        "retained",
        "changed_pct",
    ]
    print(f"{'group':22}", *(f"{c:>15}" for c in cols))
    for label, row in summary.items():
        print(
            f"{label:22}",
            *(f"{row[c]:15.9f}" if row[c] is not None else f"{'--':>15}" for c in cols),
        )


if __name__ == "__main__":
    main()
