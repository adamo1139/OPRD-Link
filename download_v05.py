"""Download the five published v0.5 revisions to NVMe without a second weight cache."""

import json
import os
import re
import shutil
import time
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"

from huggingface_hub import HfApi, snapshot_download
from geometry import file_hash
from publish_recovery import FILES, WEIGHTS, verify_remote

MODES = ("spectrum", "corr", "cov", "bw", "var")
GIB = 2**30


def plan(root, mode, api):
    run = root / "runs" / f"link-v05-{mode}-200"
    receipt = json.loads((run / "published.json").read_text())
    repo = f"RockTheBoat/poziomka-instruct-OPRD-Link-v05-{mode}-200"
    rev = receipt["url"].split("/")[-1]
    if (
        not re.fullmatch("[0-9a-f]{40}", rev)
        or receipt["url"] != f"https://huggingface.co/{repo}/tree/{rev}"
    ):
        raise ValueError(f"Unexpected receipt for {mode}")
    info = api.model_info(repo, revision=rev, files_metadata=True)
    files = {f.rfilename: f for f in info.siblings}
    digest = receipt["sha256"]
    if info.sha != rev or files[WEIGHTS].lfs.sha256 != digest:
        raise ValueError(f"HF revision or digest mismatch for {mode}")
    folder = root / "eval-v05" / mode
    folder.mkdir(parents=True, exist_ok=True)
    if folder.resolve() != folder or any(
        (folder / f).is_symlink() for f in (*FILES, "README.md", ".ready", ".cache")
    ):
        raise ValueError(f"Unexpected symlink in {folder}")
    weight = folder / WEIGHTS
    valid = (
        weight.is_file()
        and weight.stat().st_size == files[WEIGHTS].size
        and file_hash(weight) == digest
    )
    if not valid:
        (folder / ".ready").unlink(missing_ok=True)
        if weight.exists():
            raise ValueError(
                f"Unexpected local weights, move aside before retrying: {weight}"
            )
    names = [name for name in (*FILES, "README.md") if name != WEIGHTS or not valid]
    return folder, repo, info, digest, names, sum(files[n].size for n in names)


def retry(fn):
    for delay in (0, 10, 30, 60):
        time.sleep(delay)
        try:
            return fn()
        except (ValueError, KeyError):
            raise
        except Exception as exc:
            if delay == 60:
                raise
            print("Retrying", exc, flush=True)


def download(root):
    root = root.resolve()
    api = HfApi()
    jobs = [retry(lambda: plan(root, mode, api)) for mode in MODES]
    need = sum(job[-1] for job in jobs) + 2 * GIB
    free = shutil.disk_usage(root / "eval-v05").free
    print(f"Required including reserve {need / GIB:.2f} GiB, free {free / GIB:.2f} GiB")
    if free < need:
        raise SystemExit("Insufficient space for all five models")
    for folder, repo, info, digest, names, size in jobs:
        print(repo, info.sha, flush=True)
        if shutil.disk_usage(folder).free < size + 2 * GIB:
            raise SystemExit("Insufficient free space")
        marker = folder / ".ready"
        marker.unlink(missing_ok=True)
        retry(
            lambda: snapshot_download(
                repo_id=repo,
                revision=info.sha,
                local_dir=folder,
                allow_patterns=names,
                max_workers=1,
            )
        )
        if WEIGHTS in names and file_hash(folder / WEIGHTS) != digest:
            raise ValueError(f"Downloaded weight hash mismatch in {folder}")
        verify_remote(info, folder, digest, (folder / "README.md").read_text())
        marker.write_text(
            json.dumps(dict(revision=info.sha, size=(folder / WEIGHTS).stat().st_size))
        )
        print("Verified", folder, flush=True)


if __name__ == "__main__":
    download(Path(os.environ.get("LINK_ROOT", "/media/nvme_2tb/maked/poziomka_link")))
