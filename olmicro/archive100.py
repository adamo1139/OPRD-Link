"""Publish the two measured pilot exports and remove only verified final weights."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

from prepare import PAIR, HASHES, digest

RUNS = {
    "D32": ("vanilla-train-20261229-012235", 10.647261054081927),
    "D33": ("d33-rms-normalized-20261229-014317", 3.7137449695114144),
}
WEIGHT = "model.safetensors"


def verify(info, files, sha):
    entries = {e.rfilename: e for e in info.siblings}
    if not info.sha or info.private or set(entries) - {".gitattributes"} != set(files):
        raise ValueError("Unexpected HF contents or visibility")
    for name, value in files.items():
        entry = entries[name]
        if name == WEIGHT:
            ok = entry.lfs and entry.lfs.sha256 == sha
        else:
            data = value if isinstance(value, bytes) else value.read_bytes()
            if entry.lfs:
                ok = entry.lfs.sha256 == hashlib.sha256(data).hexdigest()
            else:
                ok = (
                    entry.blob_id
                    == hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
                )
        if not ok:
            raise ValueError(f"Remote mismatch: {name}")


def publish(api, root, label):
    name, expected = RUNS[label]
    repo = f"RockTheBoat/olmicro-810m-OPRD-{label}-100"
    run = root / "runs" / name
    folder = run / "step_00100"
    weight = folder / WEIGHT
    marker = folder / "checkpoint_complete"
    receipt = folder / "hf_verified.json"
    if folder.resolve(strict=True) != folder or any(
        p.is_symlink() for p in (weight, marker, receipt)
    ):
        raise ValueError(f"Unexpected path {folder}")
    cfg = json.loads((run / "args.json").read_text())
    row = json.loads((run / "metrics.jsonl").read_text().splitlines()[-1])
    if (
        cfg["pair"] != PAIR
        or cfg["steps"] != 100
        or cfg["smoke"]
        or cfg.get("normalized", False) != (label == "D33")
        or row["step"] != 100
        or not abs(row["eval_nll"] - expected) < 1e-5
    ):
        raise ValueError(f"Unexpected pilot {run}")
    loss = "raw" if label == "D32" else "per-token RMS-normalized"
    card = f"""---
base_model: allenai/olmicro-810m-base
datasets:
- Salesforce/wikitext
tags: [experimental, knowledge-distillation, oprd]
---

# Olmicro 810M · OPRD {label} · step 100

Experimental negative result. WikiText-2 raw test NLL rose from 3.22285 to
{expected:.5f} on 128 fixed windows of 512 tokens. Teacher NLL was 2.82884.

The student started at stage1-step0004000 and the frozen teacher at
stage1-step0191000. Training used {loss} MSE over 15 blocks on student
continuations of WikiText-2 training prefixes. Final norm and LM head were
frozen. Batch {cfg["batch"]}, peak LR {cfg["lr"]:g}, 100 AdamW updates.

Review the custom model code before enabling `trust_remote_code`.
[Training code](https://github.com/adamo1139/OPRD-Link/tree/main/olmicro)
"""
    return publish_export(api, folder, repo, card, f"Archive {label} step 100")


def publish_export(api, folder, repo, card, message, *, hashes=None):
    weight = folder / WEIGHT
    marker = folder / "checkpoint_complete"
    receipt = folder / "hf_verified.json"
    files = {"README.md": card.encode(), WEIGHT: weight}
    for path, sha in (HASHES if hashes is None else hashes).items():
        if path.startswith("student/") and Path(path).name != WEIGHT:
            f = folder / Path(path).name
            if f.is_symlink() or digest(f) != sha:
                raise ValueError(f"Unexpected asset {f}")
            files[f.name] = f
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if saved["repo"] != repo:
            raise ValueError("Receipt mismatch")
        sha = saved["sha256"]
        revision = saved["revision"]
        if weight.exists() and digest(weight) != sha:
            raise ValueError("Local weights differ from receipt")
    else:
        if not marker.is_file() or not weight.is_file() or weight.stat().st_size == 0:
            raise ValueError(f"Incomplete export {folder}")
        sha = digest(weight)
        api.create_repo(repo, private=False, exist_ok=True)
        existing = api.model_info(repo, files_metadata=True)
        if any(f.rfilename != ".gitattributes" for f in (existing.siblings or [])):
            verify(existing, files, sha)
            revision = existing.sha
        else:
            ops = [
                CommitOperationAdd(path_in_repo=k, path_or_fileobj=v)
                for k, v in files.items()
            ]
            revision = api.create_commit(
                repo_id=repo,
                operations=ops,
                parent_commit=existing.sha,
                commit_message=message,
            ).oid
    info = api.model_info(repo, revision=revision, files_metadata=True)
    verify(info, files, sha)
    if info.sha != revision:
        raise ValueError("Unexpected HF revision")
    if not receipt.exists():
        with receipt.open("x") as f:
            json.dump(dict(repo=repo, revision=revision, sha256=sha), f, indent=2)
    print(f"Verified https://huggingface.co/{repo}/tree/{revision}", flush=True)
    return weight, sha


def archive(api, root):
    verified = [publish(api, root, label) for label in RUNS]
    clean_verified(root, verified)


def clean_verified(root, verified):
    for weight, sha in verified:
        if weight.exists() and (weight.resolve() != weight or digest(weight) != sha):
            raise ValueError(f"Local file changed: {weight}")
    for weight, _ in verified:
        (weight.parent / "checkpoint_complete").unlink(missing_ok=True)
        if weight.exists():
            weight.unlink()
            print("Removed", weight)
    print(f"Free: {shutil.disk_usage(root).free / 2**30:.2f} GiB")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--publish-and-clean", action="store_true", required=True)
    p.parse_args()
    archive(
        HfApi(token=True),
        Path(os.getenv("OL_ROOT", "/media/nvme_2tb/maked/olmicro_oprd")).resolve(
            strict=True
        ),
    )
