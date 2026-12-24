"""Summarize and optionally publish the Run15 OPRD-Link 256D experiment."""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch
from huggingface_hub import CommitOperationAdd, HfApi
from safetensors import safe_open

from geometry import file_hash

FILES = (
    "model.safetensors",
    "config.json",
    "generation_config.json",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "configuration_bailing_moe_v2.py",
    "modeling_bailing_moe_v2.py",
)


def summary(run):
    args = json.loads((run / "args.json").read_text())
    rows = [
        json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()
    ]
    train = [r for r in rows if not r.get("eval")]
    ev = [r for r in rows if r.get("eval")]
    steps = args["steps"]
    if (
        [r["step"] for r in train] != list(range(1, steps + 1))
        or not ev
        or ev[0]["step"] != 0
        or ev[-1]["step"] != steps
    ):
        raise ValueError("Missing steps or evaluations")
    width = min(5, steps)
    changes = []
    for key in (
        "loss",
        "hidden_global_distance",
        "hidden_channel_distance",
        "hidden_norm_error",
        "delta_global_distance",
        "delta_channel_distance",
        "delta_norm_error",
        "grad_norm",
        "kl_k1",
    ):
        first, last = (
            mean(r[key] for r in group) for group in (train[:width], train[-width:])
        )
        changes.append(f"| {key} | {first:.5f} | {last:.5f} | {last - first:+.5f} |")
    evaluations = [
        f"| {r['step']} | {r['kl_k1']:.4f} | {r['kl_k3']:.4f} | {r['kl_seq']:.2f} | {r['len']:.1f} | {r['truncated']:.1%} |"
        for r in ev
    ]
    sequences = sum(r["sequences"] for r in train)
    tokens = sum(r["tokens"] for r in train)
    return (
        f"""---
language: pl
base_model: cpral/poziomka_instruct_eksperyment_bieg15_5214
tags:
- moe
- knowledge-distillation
- oprd-link
- experimental
---

# Poziomka Run15 · OPRD-Link 256D · step {steps}

Experimental Polish MoE checkpoint after representation distillation, before any token-level repair.
This is a standalone student. Inference requires the included Bailing model code. Review it before enabling `trust_remote_code` and pin a revision.

[Poziomka Run15](https://huggingface.co/cpral/poziomka_instruct_eksperyment_bieg15_5214) generated **{sequences:,} responses** ({tokens:,} response tokens).
[OPRD-Link](https://github.com/adamo1139/OPRD-Link) aligned 16 student blocks with 40 blocks of [Instruktor Lotnictwa 7B 2](https://huggingface.co/cpral/instruktor-lotnictwa-7B-2-hf) using separate frozen transport plans for hidden states and residual changes.

- AdamW, peak LR {args["lr"]}, {int(steps * args["warmup"])} warmup steps, {args["lr_schedule"]} schedule after warmup, global batch {args["global_batch_size"]}.
- Maximum response length {args["max_new_tokens"]} tokens. Full sequence limit {args["max_seq_len"]}.
- Hidden weight {1 - args["delta_weight"]:g}, residual change weight {args["delta_weight"]:g}, log-norm penalty coefficient {args["norm_weight"]:g}.
- Frozen router weights, final normalization and output head. Export in BF16 with FP32 routers.
- Link SHA-256 `{args["link_digest"]}`.

## Training diagnostics

Unweighted means of step metrics on fresh student responses. Lower geometric distances indicate closer projected representations. Different batches contain different prompts and sampled tokens.

| Metric | First {width} steps | Last {width} steps | Change |
|---|---:|---:|---:|
"""
        + "\n".join(changes)
        + """

## Evaluation on sampled responses

K1 and K3 estimate reverse KL from student to teacher per token. These metrics measure distributional agreement. Conversational quality remains unverified pending [Łodyga](https://github.com/adamo1139/lodyga) evaluation.

| Step | K1 | K3 | KL per sequence | Mean response tokens | Length limit reached |
|---:|---:|---:|---:|---:|---:|
"""
        + "\n".join(evaluations)
        + "\n"
    )


def reference_shapes(student):
    shapes = {}
    for shard in student.glob("*.safetensors"):
        with safe_open(shard, framework="pt", device="cpu") as source:
            for key in source.keys():
                if key in shapes:
                    raise ValueError(f"Duplicate student key: {key}")
                shapes[key] = source.get_slice(key).get_shape()
    if not shapes:
        raise FileNotFoundError(f"No original student weights in {student}")
    index = student / "model.safetensors.index.json"
    if index.exists() and set(json.loads(index.read_text())["weight_map"]) != set(
        shapes
    ):
        raise ValueError("Student shards disagree with original index")
    return shapes


def verify(folder, student):
    for name in (*FILES, "checkpoint_complete"):
        if not (folder / name).is_file():
            raise FileNotFoundError(folder / name)
    with safe_open(
        folder / "model.safetensors", framework="pt", device="cpu"
    ) as weights:
        keys = set(weights.keys())
        expected = reference_shapes(student)
        missing = sorted(expected.keys() - keys)
        extra = sorted(keys - expected.keys())
        if missing or extra:
            raise ValueError(
                f"Missing ({len(missing)}): {missing[:8]}, unexpected ({len(extra)}): {extra[:8]}"
            )
        if not any(".mlp.gate.weight" in key for key in keys):
            raise ValueError("No Bailing router weights")
        for key in sorted(keys):
            t = weights.get_tensor(key)
            if list(t.shape) != expected[key]:
                raise ValueError(
                    f"{key}: expected {expected[key]}, got {list(t.shape)}"
                )
            dtype = torch.float32 if ".mlp.gate." in key else torch.bfloat16
            if t.dtype != dtype or not torch.isfinite(t).all():
                raise ValueError(f"Unexpected dtype or nonfinite values in {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    card = summary(args.run)
    print(card, flush=True)
    settings = json.loads((args.run / "args.json").read_text())
    steps = settings["steps"]
    folder = args.run / f"step_{steps:05d}"
    verify(folder, Path(settings["student"]))
    digest = file_hash(folder / "model.safetensors")
    print("Checkpoint OK", digest, flush=True)
    if not args.publish:
        return
    api = HfApi()
    api.create_repo(args.repo, private=False, exist_ok=True)
    info = api.model_info(args.repo)
    if info.private or any(
        f.rfilename != ".gitattributes" for f in info.siblings or []
    ):
        raise ValueError("Choose a fresh public repository")
    ops = [
        CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(folder / name))
        for name in FILES
    ]
    ops.append(
        CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card.encode())
    )
    commit = api.create_commit(
        repo_id=args.repo,
        operations=ops,
        commit_message=f"Publish OPRD-Link step {steps}",
    )
    uploaded = api.model_info(args.repo, revision=commit.oid, files_metadata=True)
    files = {f.rfilename: f for f in uploaded.siblings}
    if (
        not set(FILES) <= files.keys()
        or files["model.safetensors"].lfs.sha256 != digest
    ):
        raise RuntimeError("Remote file verification failed")
    print("Verified", commit.commit_url)


if __name__ == "__main__":
    main()
