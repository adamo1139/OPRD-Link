"""Sample complete no-think conversations from the judged Polskie Sprawy v8 JSONL."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from common import read_jsonl, write_jsonl
from geometry import file_hash


def eligible(row, min_turns=1):
    score = (row.get("jakosc") or {}).get("ocena")
    if (
        (row.get("meta") or {}).get("thinking") != "off"
        or not isinstance(score, (float, int))
        or not score >= 50
    ):
        return False
    messages = row["messages"]
    if not messages or messages[-1]["role"] != "assistant":
        return False
    if messages[0]["role"] == "system":
        messages = messages[1:]
    return len(messages) >= 2 * min_turns and all(
        m["role"] == ("user", "assistant")[i % 2]
        and not m.get("reasoning_content")
        and isinstance(m.get("content"), str)
        and m["content"].strip()
        and not any(
            tag in m["content"]
            for tag in ("<think>", "</think>", "<|im_start|>", "<|im_end|>")
        )
        for i, m in enumerate(messages)
    )


def encode(tok, row, limit):
    data = tok.apply_chat_template(
        row["messages"],
        tokenize=True,
        enable_thinking=False,
        add_generation_prompt=False,
        return_dict=True,
        return_assistant_tokens_mask=True,
    )
    ids = data["input_ids"]
    if len(ids) > limit:
        return None
    mask = data["assistant_masks"]
    targets = [i for i, v in enumerate(mask) if v]
    end = tok.convert_tokens_to_ids("<|im_end|>")
    turns = sum(m["role"] == "assistant" for m in row["messages"])
    if (
        len(mask) != len(ids)
        or not targets
        or targets[0] == 0
        or sum(ids[i] == end for i in targets) != turns
        or sum(v and not mask[i - 1] for i, v in enumerate(mask)) != turns
    ):
        raise ValueError(f"Invalid v13 assistant mask for {row['id']}")
    return dict(id=row["id"], ids=ids, targets=targets, turns=turns)


def prepare(src, exclude, tok, n, val, limit, seed, min_turns=1):
    banned = {str(r["id"]).rsplit(":", 1)[0] for r in read_jsonl(exclude)}
    offsets = []
    with src.open("rb") as f:
        offset = 0
        for line in f:
            if line.strip():
                r = json.loads(line)
                if str(r["id"]) not in banned and eligible(r, min_turns):
                    offsets.append(offset)
            offset += len(line)
        print("Eligible", len(offsets), flush=True)
        random.Random(seed).shuffle(offsets)
        rows = []
        too_long = 0
        for offset in offsets:
            f.seek(offset)
            r = json.loads(f.readline())
            if str(r["id"]) in banned:
                continue
            item = encode(tok, r, limit)
            if item is None:
                too_long += 1
                continue
            banned.add(str(r["id"]))
            rows.append(item)
            if len(rows) % 1000 == 0:
                print("Encoded", len(rows), flush=True)
            if len(rows) == n + val:
                print("Over limit in sampled candidates", too_long, flush=True)
                return rows[:n], rows[n:]
    raise ValueError(
        f"Insufficient eligible conversations: {len(rows)}/{n + val}, over limit: {too_long}"
    )


def main():
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "student", "exclude", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--count", type=int, default=20000)
    p.add_argument("--val", type=int, default=128)
    p.add_argument("--limit", type=int, default=2048)
    p.add_argument(
        "--min-turns", type=int, default=1, help="Minimum complete user/assistant pairs"
    )
    p.add_argument("--seed", type=int, default=221)
    a = p.parse_args()
    if min(a.count, a.val, a.limit, a.min_turns) < 1 or a.out.exists():
        p.error("Use positive sizes and a new output directory")
    src = a.source
    if not src.is_file():
        from huggingface_hub import hf_hub_download

        src = Path(
            hf_hub_download(
                "cpral/polskie-sprawy-v8-jakosc50",
                "sft.jsonl",
                revision="06e8ee2726a105a9ea7ffe9b3237436c0126d36b",
                repo_type="dataset",
                local_dir=a.source.parent,
            )
        )
    tok = AutoTokenizer.from_pretrained(a.student, trust_remote_code=True)
    train, val = prepare(
        src, a.exclude, tok, a.count, a.val, a.limit, a.seed, a.min_turns
    )
    a.out.mkdir(parents=True)
    info = dict(
        seed=a.seed,
        min_turns=a.min_turns,
        limit=a.limit,
        source=str(src),
        source_sha256=file_hash(src),
        exclude_sha256=file_hash(a.exclude),
        tokenizer={
            k: file_hash(a.student / k)
            for k in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
        },
    )
    for split, rows in [("train", train), ("val", val)]:
        path = a.out / (split + ".jsonl")
        write_jsonl(path, rows)
        info[split] = dict(
            count=len(rows),
            turn_counts=dict(sorted(Counter(r["turns"] for r in rows).items())),
            over_2048=sum(len(r["ids"]) > 2048 for r in rows),
            max_length=max(len(r["ids"]) for r in rows),
            tokens=sum(len(r["ids"]) for r in rows),
            targets=sum(len(r["targets"]) for r in rows),
            sha256=file_hash(path),
        )
    (a.out / "manifest.json").write_text(json.dumps(info, indent=2))
    print(info, flush=True)


if __name__ == "__main__":
    main()
