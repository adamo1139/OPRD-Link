"""Fit Link on disjoint groups of fresh Run15 responses."""

import argparse
import json
import random
from pathlib import Path
import torch
from common import load_model, check_same_vocab, write_jsonl
from geometry import identity, load_link
from calibration import calibrate
from moe_fast import patch_model
from train import Rollouts


def collect(args, tok):
    ro = Rollouts(args, tok)
    # Dataset IDs end in :turn. Avoid overlap between prefixes of a conversation.
    groups = {}
    rng = random.Random(args.seed)
    rng.shuffle(ro.prompts)
    for row in ro.prompts:
        group = str(row["id"]).rsplit(":", 1)[0]
        groups.setdefault(group, row)
    prompts = list(groups.values())[: args.count]
    if len(prompts) != args.count or len(prompts) < 2:
        raise ValueError(f"Need {args.count} distinct training conversations, got {len(prompts)}")
    cut = max(1, int(len(prompts) * 0.8))
    seqs = []
    for offset in range(0, len(prompts), args.generate_batch):
        chunk = prompts[offset : offset + args.generate_batch]
        batch = ro.generate(chunk)
        for row, seq in zip(chunk, batch):
            start, end = seq["start"], len(seq["ids"])
            n = min(args.positions, end - start)
            positions = [start + ((2 * i + 1) * (end - start)) // (2 * n) for i in range(n)]
            seqs.append(
                dict(
                    id=row["id"],
                    ids=seq["ids"],
                    start=start,
                    positions=positions,
                    split="fit" if len(seqs) < cut else "val",
                )
            )
    return seqs[:cut], seqs[cut:]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("student", "teacher", "prompts", "out"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--sglang", default="http://127.0.0.1:30400")
    p.add_argument("--student-device", default="cuda:2")
    p.add_argument("--teacher-device", default="cuda:1")
    p.add_argument("--work-device", default="cuda:3")
    p.add_argument("--epsilon", type=float, default=0.05)
    p.add_argument("--gap-weight", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    for name, n in [
        ("count", 4096),
        ("positions", 64),
        ("dim", 256),
        ("channel", 8),
        ("batch-tokens", 2048),
        ("max-new-tokens", 256),
        ("max-seq-len", 2048),
        ("generate-batch", 128),
    ]:
        p.add_argument("--" + name, type=int, default=n)
    p.set_defaults(samples=1, eval_prompts=None, eval_n=0, temperature=1.0)
    a = p.parse_args()
    if (
        min(a.dim, a.channel, a.positions, a.generate_batch, a.max_new_tokens) <= 0
        or a.dim % a.channel
        or not (a.max_new_tokens < a.max_seq_len <= a.batch_tokens)
        or a.count < 2
        or a.epsilon <= 0
        or a.gap_weight < 0
    ):
        p.error("Check dimensions, sample counts, epsilon and token budgets")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.student)
    check_same_vocab(tok, AutoTokenizer.from_pretrained(a.teacher))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "link.pt"
    if dest.exists() or (out / "sequences.jsonl").exists():
        p.error("Choose a new --out")
    torch.manual_seed(a.seed)
    ids = {role: identity(getattr(a, role)) for role in ("student", "teacher")}
    fit, val = collect(a, tok)
    write_jsonl(out / "sequences.jsonl", fit + val)
    manifest = dict(
        args=vars(a),
        identity=ids,
        torch=str(torch.__version__),
        fit_tokens=sum(len(s["positions"]) for s in fit),
        val_tokens=sum(len(s["positions"]) for s in val),
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    student = load_model(a.student, a.student_device)
    teacher = load_model(a.teacher, a.teacher_device)
    for model in (student, teacher):
        patch_model(model, chunk_tokens=256)
        model.requires_grad_(False)
    adapter, report = calibrate(student, teacher, fit, val, ids, a)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    tmp = out / "link.pt.tmp"
    torch.save(adapter, tmp)
    for role in ids:
        load_link(tmp, role, "cpu")
    tmp.rename(dest)
    print("Link ready", dest, flush=True)


if __name__ == "__main__":
    main()
