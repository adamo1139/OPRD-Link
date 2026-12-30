"""Retire redundant rolling exports independently of training."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil

GIB = 2**30
OLD = {"flexkd-d40", "delta-d43", "delta-d44", "link-d45", "link-d46"}


def read(path):
    return json.loads(path.read_text())


def clean(root):
    from safetensors import safe_open

    for run in sorted((root / "runs").glob("*-train-*")):
        if (
            run.name.split("-train-")[0] not in OLD
            or run.resolve() != run
            or not (run / "args.json").is_file()
        ):
            continue
        cfg = read(run / "args.json")
        if cfg.get("smoke", True) or not cfg.get("steps"):
            continue
        final = run / f"step_{cfg['steps']:05d}"
        rolling = run / "rolling"
        latest = rolling / "latest"
        if not latest.is_symlink() or rolling.resolve() != rolling:
            continue
        old = latest.resolve()
        if (
            old.parent != rolling
            or not re.fullmatch(r"step_\d{5}", old.name)
            or int(old.name[5:]) >= cfg["steps"]
        ):
            continue
        weight = old / "model.safetensors"
        saved = final / "model.safetensors"
        files = [
            weight,
            saved,
            old / "checkpoint_complete",
            final / "checkpoint_complete",
        ]
        if not all(p.is_file() and p.resolve() == p for p in files):
            continue
        if saved.stat().st_size != weight.stat().st_size or saved.stat().st_size < GIB:
            continue

        def shapes(path):
            with safe_open(path, framework="pt", device="cpu") as f:
                return {k: f.get_slice(k).get_shape() for k in f.keys()}

        if shapes(weight) != shapes(saved):
            continue
        print("Retiring rolling weights", weight, "keeping", saved, flush=True)
        weight.unlink()
        (old / "checkpoint_complete").unlink()
        latest.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-rolling", action="store_true", required=True)
    parser.parse_args()
    root = Path(
        os.environ.get("OL_ROOT", "/media/nvme_2tb/maked/olmicro_oprd")
    ).resolve(strict=True)
    before = shutil.disk_usage(root).free
    clean(root)
    after = shutil.disk_usage(root).free
    print(f"Free GiB {before / GIB:.2f} -> {after / GIB:.2f}")
