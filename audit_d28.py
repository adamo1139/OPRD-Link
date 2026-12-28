"""Reproduce D28 counts from original or re-encoded splits, without model weights."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

DIGEST = {
    "train": "c73705c63e44f7dc67cc88407fe8273324bfc8d9606860b7b4b1aebf94fcce11",
    "val": "b95796b1d490b4e550214d444036c36c86b22f6a1a0e0a9f4048c6f1fe42fa74",
    "source": "57eb97677c62fda89e5681dd091371024e7434174a4a87939d34b65ebb53d2d4",
}


def stats(items):
    values = sorted(items)
    return dict(
        n=len(values),
        mean=round(mean(values), 3),
        total=sum(values),
        p50=values[(len(values) - 1) // 2],
        p90=values[(len(values) - 1) * 90 // 100],
        p99=values[(len(values) - 1) * 99 // 100],
        maximum=values[-1],
    )


def spans(row):
    # APT4 v13: header and end delimiters verified against the D28 tokenizer.
    ids = row["ids"]
    starts = [
        i + 5
        for i, x in enumerate(ids)
        if x == 3 and ids[i : i + 5] == [3, 322, 3988, 19681, 17]
    ]
    ends = [ids.index(4, i) for i in starts]
    if (
        not starts
        or [t for i, j in zip(starts, ends) for t in range(i, j + 1)] != row["targets"]
    ):
        raise ValueError(f"Unexpected assistant mask: {row['id']}")
    return [(i, j - i + 1) for i, j in zip(starts, ends)]


def audit(data, source):
    lookup = {}
    results = {}
    for split in ("train", "val"):
        digest = hashlib.sha256()
        lengths, turns, by_turn = [], Counter(), defaultdict(list)
        with (data / f"{split}.jsonl").open() as f:
            for line in f:
                r = json.loads(line)
                r.pop("turns", None)
                digest.update((json.dumps(r, ensure_ascii=False) + "\n").encode())
                answers = spans(r)
                if r["id"] in lookup:
                    raise ValueError("Repeated ID")
                lookup[r["id"]] = (split, answers)
                lengths.append(len(r["ids"]))
                turns[len(answers)] += 1
                for t, pair in enumerate(answers, 1):
                    by_turn[t].append(pair)
        if digest.hexdigest() != DIGEST[split]:
            raise ValueError(f"Not the D28 {split} split")
        results[split] = dict(
            length=stats(lengths),
            turns=turns,
            above_1024=sum(x > 1024 for x in lengths),
            per_turn={
                t: dict(
                    prefix=stats(i for i, n in pairs),
                    targets=stats(n for i, n in pairs),
                )
                for t, pairs in sorted(by_turn.items())
            },
        )
    quality = defaultdict(list)
    models = defaultdict(lambda: defaultdict(Counter))
    tokens = defaultdict(lambda: defaultdict(Counter))
    digest = hashlib.sha256()
    for line in source.open("rb"):
        digest.update(line)
        r = json.loads(line)
        if r["id"] not in lookup:
            continue
        split, answers = lookup.pop(r["id"])
        quality[split].append(r["jakosc"]["ocena"])
        names = r["meta"].get("turn_models") or []
        if r["meta"]["thinking"] != "off" or len(answers) != sum(
            m["role"] == "assistant" for m in r["messages"]
        ):
            raise ValueError("Source mismatch")
        for t, (_, n) in enumerate(answers):
            name = names[t] if len(names) == len(answers) else "unknown"
            models[split][t + 1][name] += 1
            tokens[split][t + 1][name] += n
    if lookup or digest.hexdigest() != DIGEST["source"]:
        raise ValueError("Incomplete or wrong source")
    for split in results:
        results[split].update(
            quality=stats(quality[split]),
            models=models[split],
            model_targets=tokens[split],
        )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--source", type=Path)
    args = p.parse_args()
    src = args.source or Path(
        json.loads((args.data / "manifest.json").read_text())["source"]
    )
    print(json.dumps(audit(args.data, src), ensure_ascii=False, indent=2))
