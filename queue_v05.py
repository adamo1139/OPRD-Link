"""One fixed five-run campaign. Re-run the same launcher after interruption."""

import fcntl
import json
import os
import subprocess
import time
import traceback
from pathlib import Path

from huggingface_hub import HfApi

from link_v4 import checkpoint_budget
from publish_checkpoint import FILES
from publish_recovery import WEIGHTS, publish, remove_weights

MODES = ("spectrum", "corr", "cov", "bw", "var")
STUDENT = "poziomka_instruct_eksperyment_bieg15_5214."


def command(mode, data, steps=200):
    return [
        "bash",
        "run_rig.sh",
        "train",
        *f"""
    --global-batch-size 64 --micro-sequences 4 --micro-tokens 2048
    --seed 0 --steps {steps} --lr 1e-5 --warmup-steps 5 --lr-schedule constant
    --weight-decay 0 --grad-clip 1 --power-weight 0 --geo-weight 1 --replay-weight 1
    --balance-gradients --balance-shares 0.5 0 0.5 --balance-ema 0.8 --balance-interval 1
    --replay-batch 8 --eval-every 25 --eval-n 64 --fixed-nll-factor 3
    --rolling-save-every 0 --save-every {steps} --wandb-project poziomka-oprd-link
    """.split(),
        "--replay-dir",
        str(data),
        "--var-curriculum",
        mode,
    ]


def model_card(run, mode, base):
    cfg = json.loads((run / "args.json").read_text())
    expected = dict(
        student=str(base),
        var_curriculum=mode,
        steps=200,
        lr=1e-5,
        objective="link-v4",
        balance_shares=[0.5, 0, 0.5],
        power_weight=0,
        global_batch_size=64,
        replay_batch=8,
        rolling_save_every=0,
        save_every=200,
    )
    if any(cfg.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Wrong recipe in {run}")
    rows = [
        json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()
    ]
    train = [r for r in rows if not r.get("eval")]
    if (
        [r["step"] for r in train] != list(range(1, 201))
        or not rows[-1].get("eval")
        or rows[-1]["step"] != 200
    ):
        raise ValueError("Incomplete training history")
    active = [r["step"] for r in train if r["secondary_target"] > 0]
    ev = rows[-1]
    return f"""---
language: pl
base_model: cpral/poziomka_instruct_eksperyment_bieg15_5214
tags: [moe, knowledge-distillation, oprd-link, experimental]
---

# Poziomka Instruct · OPRD-Link v0.5 · {mode} · step 200

Experimental Run15 checkpoint. Each of 200 steps combined 64 on-policy
responses and 8 supervised replay conversations. Peak LR 1e-5, five warmup
steps. Target block gradient norm shares were 50% geometry and 50% replay.
No PowerOPD. The geometry starts with standard deviation matching (Var).
For non-control runs the secondary share within geometry rises from 0 to
75% as the preceding 50-step mean Var drops from 0.030 to 0.020 and can
fall again. The var control stays on Var throughout.

Selected variant: {mode}. Secondary objective active on {len(active)} steps.
First active step: {active[0] if active else "none"}.
Final fixed NLL {ev["fixed_nll"]:.5f}, truncated fraction {ev["truncated"]:.2%}.
Conversational quality has not been evaluated at publication time.

Review the model code before enabling `trust_remote_code`.
[Training code](https://github.com/adamo1139/OPRD-Link)
"""


def archive(run, mode, base):
    folder = run / "step_00200"
    receipt = folder / "hf_verified.json"
    if folder.resolve(strict=True) != folder or any(
        (folder / f).is_symlink() for f in (*FILES, "checkpoint_complete", receipt.name)
    ):
        raise ValueError(f"Unexpected symlink in {folder}")
    repo = f"RockTheBoat/poziomka-instruct-OPRD-Link-v05-{mode}-200"
    card = model_card(run, mode, base)
    digest = publish(folder, base, repo, card, True, receipt=receipt)
    remove_weights(folder, digest)
    if (folder / WEIGHTS).exists():
        raise RuntimeError(f"Retained {folder}")
    (run / "published.json").write_text(receipt.read_text())


def retry(fn):
    for delay in (0, 30, 120, 300):
        if delay:
            print("Retry in", delay, "seconds")
            time.sleep(delay)
        try:
            return fn()
        except Exception:
            if delay == 300:
                raise
            traceback.print_exc()


def experiment(runs, mode, base, data):
    run = runs / f"link-v05-{mode}-200"
    folder = run / "step_00200"
    if run.is_symlink() or folder.is_symlink():
        raise ValueError(f"Unexpected symlink in {run}")
    done = run / "published.json"
    if done.exists() and not (folder / WEIGHTS).exists():
        print("Already published", mode, json.loads(done.read_text())["url"])
        return
    if not (
        (folder / "checkpoint_complete").is_file()
        or (folder / "hf_verified.json").is_file()
    ):
        if (folder / WEIGHTS).exists():
            raise RuntimeError(f"Unmarked export, inspect {folder}")
        checkpoint_budget(runs, base, False)
        if run.exists():
            run.rename(runs / f"{run.name}-unfinished-{time.time_ns()}")
        print("Training", mode, run)
        result = subprocess.run(
            command(mode, data), env=dict(os.environ, LINK_OUT=str(run))
        )
        if not (folder / "checkpoint_complete").is_file():
            result.check_returncode()
            raise RuntimeError(f"No completed export in {run}")
    retry(lambda: archive(run, mode, base))


def main():
    root = Path(os.environ["LINK_ROOT"]).resolve()
    runs = root / "runs"
    base = Path(os.environ["LINK_ASSETS"]).resolve() / "models" / STUDENT
    data = Path(os.environ.get("SFT_DATA", root / "data/d22-v8-jakosc50-off-20k"))
    adapter = root / "adapter/white-v03.pt"
    os.environ.update(
        LINK_STUDENT=str(base),
        LINK_ADAPTER=str(adapter),
        LINK_PARALLEL="pp6",
        LINK_OBJECTIVE="link-v4",
    )
    with (runs / ".v05.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for path in (
            base / "config.json",
            adapter,
            data / "manifest.json",
            data / "train.jsonl",
            data / "val.jsonl",
        ):
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(path)
        retry(HfApi().whoami)
        failed = []
        for mode in MODES:
            try:
                experiment(runs, mode, base, data)
            except Exception:
                traceback.print_exc()
                failed.append(mode)
                print("Failed", mode, "keeping local files")
        if failed:
            raise SystemExit(
                f"Unfinished: {failed}. Review logs and rerun bash run_v05.sh"
            )
        print("All five models verified on HF. Local final weights removed.")


if __name__ == "__main__":
    main()
