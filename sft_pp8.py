"""Full SFT recovery on eight contiguous stages, one pass over fixed conversations."""

import argparse
from contextlib import nullcontext
import json
import math
import os
import time
from datetime import timedelta
from pathlib import Path
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import pipeline
from common import read_jsonl
from geometry import file_hash
from training_utils import publish_rolling_checkpoint, wandb_metrics


def ce(head, h, y):
    return F.cross_entropy(head(h).float(), y, reduction="sum")


def batch(model, rows, device, opt, training, weight=1.0, *, router=None):
    model.train(training)
    batches = pipeline.microbatches(rows, opt.micro_tokens, opt.micro_sequences)
    count = sum(len(r["targets"]) for r in rows)
    total = torch.zeros((), device=device)

    def allocate(mb):
        return torch.empty(
            len(mb),
            max(len(r["ids"]) for r in mb),
            model.config.hidden_size,
            dtype=next(model.parameters()).dtype,
            device=device,
        )

    def forward(mb, x):
        width = max(len(r["ids"]) for r in mb)
        ids = torch.tensor(
            [r["ids"] + [0] * (width - len(r["ids"])) for r in mb], device=device
        )
        mask = (
            torch.arange(width, device=device)[None, :]
            < torch.tensor([len(r["ids"]) for r in mb], device=device)[:, None]
        )
        inputs = dict(input_ids=ids) if x is None else dict(inputs_embeds=x)
        with router.capture(mask) if training and router is not None else nullcontext():
            h = model.model(
                **inputs, attention_mask=mask.long(), use_cache=False
            ).last_hidden_state
        if not model.is_last:
            return h, None
        pos = torch.tensor(
            [b * width + t for b, r in enumerate(mb) for t in r["targets"]],
            device=device,
        )
        labels = ids.flatten()[pos]
        selected = h.flatten(0, 1)[pos - 1]
        loss = 0
        for z, y in zip(selected.split(128), labels.split(128)):
            loss = loss + (
                checkpoint(ce, model.lm_head, z, y, use_reentrant=False)
                if training
                else ce(model.lm_head, z, y)
            )
        total.add_(loss.detach())
        return h, loss / count * weight

    if training:
        pipeline.schedule(batches, forward, allocate, lambda i, n: None)
    else:
        with torch.no_grad():
            rank = dist.get_rank()
            for mb in batches:
                x = pipeline.exchange(rank - 1, incoming=allocate(mb)) if rank else None
                h, _ = forward(mb, x)
                if not model.is_last:
                    pipeline.exchange(rank + 1, outgoing=h)
    dist.all_reduce(total)
    if not torch.isfinite(total):
        raise FloatingPointError("Nonfinite SFT loss")
    return dict(
        loss=total.item() / count,
        targets=count,
        sequences=len(rows),
        tokens=sum(len(r["ids"]) for r in rows),
        microbatches=len(batches),
    )


def read_split(folder, info, key):
    path = folder / (key + ".jsonl")
    if file_hash(path) != info[key]["sha256"]:
        raise ValueError(f"{key} cache mismatch")
    rows = read_jsonl(path)
    if len(rows) != info[key]["count"] or any(
        not r["targets"] or min(r["targets"]) <= 0 or max(r["targets"]) >= len(r["ids"])
        for r in rows
    ):
        raise ValueError("Invalid SFT data")
    return rows


def main():
    from train import build_model, export_hf
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("student", "data", "out"):
        p.add_argument("--" + name, required=True)
    for name, val in dict(
        global_batch_size=64,
        micro_tokens=2048,
        micro_sequences=2,
        moe_chunk_tokens=256,
        warmup_steps=5,
        eval_every=25,
        rolling_every=50,
    ).items():
        p.add_argument("--" + name.replace("_", "-"), type=int, default=val)
    p.add_argument("--train-routers", action="store_true")
    p.add_argument("--router-bias-update-rate", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--max-steps", type=int, help="Stop after this many updates in the first epoch")
    p.add_argument("--loss-roles", choices=("assistant", "user-assistant"), default="assistant")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--wandb-project", default="poziomka-oprd-link")
    a = p.parse_args()
    a.parallel, a.objective, a.attn, a.grad_ckpt = "pp8", "sft", "sdpa", True
    folder, out = Path(a.data), Path(a.out)
    info = json.loads((folder / "manifest.json").read_text())
    if (
        min(a.global_batch_size, a.micro_sequences, a.eval_every, a.warmup_steps) < 1
        or a.micro_tokens < info["limit"]
        or (a.max_steps is not None and a.max_steps < 1)
        or a.rolling_every < 0
        or a.moe_chunk_tokens < 0
        or not 0 <= a.router_bias_update_rate < 1
        or not 0 < a.lr < 1
    ):
        p.error("Invalid sizes or LR")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(minutes=30))
    rank = dist.get_rank()
    if dist.get_world_size() != 8:
        raise ValueError("PP8 requires eight processes")
    dist.all_reduce(torch.ones(1, device=device))
    control = dist.new_group(backend="gloo", timeout=timedelta(minutes=30))

    def share(value):
        obj = [value]
        dist.broadcast_object_list(obj, src=0, group=control)
        return obj[0]

    wb = None
    train = val = None
    if not rank:
        for name, digest in info["tokenizer"].items():
            if file_hash(Path(a.student) / name) != digest:
                raise ValueError("SFT tokenizer mismatch")
        train = read_split(folder, info, "train")
        val = read_split(folder, info, "val")
        if len({r["id"] for r in train + val}) != len(train) + len(val):
            raise ValueError("Repeated conversation")
        if a.smoke:
            train = sorted(train, key=lambda r: len(r["ids"]), reverse=True)[
                : 2 * a.global_batch_size
            ]
            val = val[:8]
        if a.max_steps is not None:
            train = train[: a.max_steps * a.global_batch_size]
        a.train_sequences = len(train)
        if a.loss_roles == "user-assistant":
            from transformers import AutoTokenizer
            from sft_roles import add_user_targets

            tok = AutoTokenizer.from_pretrained(a.student, local_files_only=True)
            a.user_targets = add_user_targets(train, tok)
            print("Additional training targets", a.user_targets, flush=True)
        out.mkdir(parents=True, exist_ok=False)
        (out / "args.json").write_text(
            json.dumps(dict(vars(a), dataset=info), indent=2)
        )
        if not a.smoke and a.wandb_project:
            import wandb

            wb = wandb.init(
                project=a.wandb_project, name=out.name, dir=str(out), config=vars(a)
            )
    val = share(val)
    steps = share(math.ceil(len(train) / a.global_batch_size) if not rank else None)
    model = build_model(a, device)
    router = None
    if a.train_routers or a.router_bias_update_rate:
        from moe_fast import moe_blocks
        from sft_bias import RouterBias

        gates = [block.gate for _, block in moe_blocks(model)]
        if a.train_routers:
            for gate in gates:
                gate.weight.requires_grad_(True)
        if a.router_bias_update_rate:
            router = RouterBias(gates, a.router_bias_update_rate)
    pairs = pipeline.masters(model)
    if a.train_routers:
        masters = dict(pairs)
        router_pairs = [(g.weight, masters[g.weight]) for g in gates]
    params = [master for _, master in pairs]
    optimizer = torch.optim.AdamW(params, lr=a.lr, weight_decay=0, foreach=False)
    print(
        f"PP8 rank={rank} layers={model.offset + 1}-{model.offset + len(model.model.layers)} steps={steps}",
        flush=True,
    )

    def record(step, stats, eval=False):
        peak = torch.tensor(
            torch.cuda.max_memory_allocated(device) / 2**30, device=device
        )
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        if not rank:
            row = dict(step=step, eval=eval, peak_gib=peak.item(), **stats)
            print(json.dumps(row), flush=True)
            with (out / "metrics.jsonl").open("a") as f:
                print(json.dumps(row), file=f)
            if wb:
                wb.log(wandb_metrics(row, []))

    record(0, batch(model, val, device, a, False), True)
    for step in range(1, steps + 1):
        tic = time.monotonic()
        hi = step * a.global_batch_size
        rows = share(train[hi - a.global_batch_size : hi] if not rank else None)
        lr = a.lr * min(step / a.warmup_steps, 1)
        optimizer.param_groups[0]["lr"] = lr
        stats = batch(model, rows, device, a, True, router=router)
        norm = pipeline.clip(params, 1.0)
        optimizer.step()
        if router is not None:
            stats.update(router.update(stats["tokens"]))
        with torch.no_grad():
            if a.train_routers:
                # Compare the new FP32 AdamW weights with the previous forward copy.
                delta = torch.stack([(m - p).norm() for p, m in router_pairs]).min()
                dist.all_reduce(delta, op=dist.ReduceOp.MIN)
                stats["router_weight_delta_min"] = delta.item()
                if step == 1 and not stats["router_weight_delta_min"] > 0:
                    raise RuntimeError("At least one router weight did not update")
            for param, master in pairs:
                param.copy_(master)
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        record(
            step,
            dict(**stats, lr=lr, grad_norm=norm.item(), seconds=time.monotonic() - tic),
        )
        if step in (1, 5, 10, steps) or step % a.eval_every == 0:
            record(step, batch(model, val, device, a, False), True)
        if not a.smoke and (
            step == steps or (a.rolling_every and step % a.rolling_every == 0)
        ):
            rolling = step != steps
            dest = (
                out / "rolling" / f".step_{step:05d}.tmp"
                if rolling
                else out / f"step_{step:05d}"
            )
            export_hf(model, dest, a.student, control)
            if not rank:
                if rolling:
                    publish_rolling_checkpoint(dest.parent, step)
                else:
                    (dest / "checkpoint_complete").touch()
                print("Saved", dest.parent / "latest" if rolling else dest, flush=True)
            dist.barrier(group=control)
    if wb:
        wb.finish()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
