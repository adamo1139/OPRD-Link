"""Publish one D30 final export, verify HF contents and reclaim local weights."""

import json
import math
import os
import sys
from pathlib import Path

from audit_d28 import DIGEST
from publish_checkpoint import FILES
from publish_recovery import WEIGHTS, publish, remove_weights
from queue_v05 import STUDENT, retry

RECIPES = {
    "user": (313, 20000, 1e-5, "user-assistant"),
    "bias": (313, 20000, 1e-5, "assistant"),
    "sft10k": (156, 9984, 1e-5, "assistant"),
    "lr15": (313, 20000, 1.03e-4, "assistant"),
}


def archive(folder, mode, base):
    step, count, lr, roles = RECIPES[mode]
    run = folder.parent
    receipt = folder / "hf_verified.json"
    if (
        folder.resolve(strict=True) != folder
        or folder.name != f"step_{step:05d}"
        or not run.name.startswith(f"run15-d30-{mode}-sft-pp8-train-")
        or any(
            (folder / f).is_symlink()
            for f in (*FILES, "checkpoint_complete", receipt.name)
        )
        or (run / "published.json").is_symlink()
    ):
        raise ValueError(f"Unexpected D30 path {folder}")
    a = json.loads((run / "args.json").read_text())
    expected = dict(
        student=str(base),
        objective="sft",
        parallel="pp8",
        smoke=False,
        global_batch_size=64,
        warmup_steps=5,
        lr=lr,
        loss_roles=roles,
        train_sequences=count,
        rolling_every=0,
    )
    if (
        base.name != STUDENT
        or a.get("train_routers", False) != (mode == "bias")
        or a.get("router_bias_update_rate", 0) != (1e-3 if mode == "bias" else 0)
        or any(a.get(k) != v for k, v in expected.items())
        or a["dataset"]["limit"] != 2048
        or any(a["dataset"][k]["sha256"] != DIGEST[k] for k in ("train", "val"))
    ):
        raise ValueError("Unexpected D30 recipe or data")
    ev = json.loads((run / "metrics.jsonl").read_text().strip().splitlines()[-1])
    if not (
        ev["eval"]
        and ev["step"] == step
        and ev["targets"] == 71368
        and math.isfinite(ev["loss"])
    ):
        raise ValueError("Unexpected final evaluation")
    repo = f"RockTheBoat/poziomka-instruct-Run15-D30-{mode}"
    routing = "Routers were frozen."
    if mode == "bias":
        routing = (
            "AdamW trained router weights at the same LR as the rest of the model. Expert selection biases used a "
            "zero-mean sign update at rate 1e-3 after each batch, excluding padding."
        )
        if (folder / WEIGHTS).exists():
            from safetensors import safe_open

            with safe_open(folder / WEIGHTS, framework="pt", device="cpu") as f:
                for layer in range(1, 16):
                    bias = f.get_tensor(f"model.layers.{layer}.mlp.gate.expert_bias")
                    if not bias.count_nonzero().item():
                        raise ValueError(f"Zero expert bias in layer {layer}")
    card = f"""---
language: pl
base_model: cpral/poziomka_instruct_eksperyment_bieg15_5214
datasets:
- cpral/polskie-sprawy-v8-jakosc50
tags: [moe, sft, experimental]
---

# Poziomka Instruct · Run15 D30 · {mode}

This SFT ablation starts from Run15. It uses the first {count:,} conversations
from the D28 sample (thinking off, quality >= 50, maximum length 2048).
Training loss roles were {roles}. AdamW used batch size 64, {step} updates,
five warmup steps and peak LR {lr:g}. {routing}
Assistant-only validation loss was {ev["loss"]:.5f} on 128 conversations.

Review the model code before enabling `trust_remote_code`.
[Training code and data audit](https://github.com/adamo1139/OPRD-Link)
"""
    digest = retry(lambda: publish(folder, base, repo, card, True, receipt=receipt))
    (run / "published.json").write_text(receipt.read_text())
    remove_weights(folder, digest)
    if (folder / WEIGHTS).exists():
        raise RuntimeError(f"Retained {folder}")


if __name__ == "__main__":
    archive(Path(sys.argv[2]), sys.argv[1], Path(os.environ["SFT_MODEL"]))
