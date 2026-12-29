"""D38: next-token training from the D37 time-limited final export."""

import argparse
import json
import os
import time
from pathlib import Path
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from safetensors.torch import load_model
from prepare import PAIR, HASHES, digest
from train import load_transformers, blocks, evaluate, gap_closed, save_due, save_step

SOURCE = "teacher-io-d37-train-20261229-022508/step_02130"
STUDENT = 3.222847854973457
TEACHER = 2.8288386621358494
D37 = 4.576588240621608


def check_source(path):
    if (
        path.name != "step_02130"
        or not (path / "checkpoint_complete").is_file()
        or not (path / "model.safetensors").is_file()
    ):
        raise ValueError(f"Missing completed D37 export: {path}")
    cfg = json.loads((path.parent / "args.json").read_text())
    row = json.loads((path.parent / "metrics.jsonl").read_text().splitlines()[-1])
    if not (
        cfg["pair"] == PAIR
        and cfg["teacher_io"]
        and cfg["normalized"]
        and not cfg["smoke"]
        and cfg["batch"] == 1024
        and row["step"] == 2130
        and abs(row["eval_nll"] - D37) < 0.001
    ):
        raise ValueError("Unexpected D37 run")


def train_offsets(size, length, count, seed):
    # Adjacent windows share one context token, never a target within a pass.
    n = (size - 1) // length
    if n < 1:
        raise ValueError("Training split too short")
    rng = torch.Generator().manual_seed(seed)
    chunks = []
    while count:
        take = min(count, n)
        offset = torch.randint(size - n * length, (1,), generator=rng)
        chunks.append(torch.randperm(n, generator=rng)[:take] * length + offset)
        count -= take
    return torch.cat(chunks)


def cpt_backward(model, windows, micro):
    model.zero_grad(set_to_none=True)
    total = torch.zeros((), device=windows.device)
    for i in range(0, len(windows), micro):
        part = windows[i : i + micro]
        with model.no_sync() if i + micro < len(windows) else nullcontext():
            logits = model(part[:, :-1].contiguous(), use_cache=False).logits
            loss = F.cross_entropy(
                logits.flatten(0, 1).float(), part[:, 1:].reshape(-1)
            ) * (len(part) / len(windows))
            loss.backward()
            total.add_(loss.detach())
            del logits, loss
    return total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sequences", type=int, default=20000)
    p.add_argument("--length", type=int, default=128)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--micro", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=221)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--rolling-every", type=int, default=50)
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    rank, world, local = [
        int(os.environ[k]) for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK")
    ]
    if (
        min(a.length, a.batch, a.micro, a.sequences, a.eval_every) < 1
        or a.batch % world
        or a.sequences % world
        or a.rolling_every < 0
        or not 0 < a.lr < 1
    ):
        p.error(
            "Check positive settings and divisibility of batch and sequences by world size"
        )
    if a.smoke:
        a.sequences = min(a.sequences, 2 * a.batch)
    a.steps = (a.sequences + a.batch - 1) // a.batch
    path = a.root / "runs" / SOURCE
    check_source(path)
    factory = load_transformers()
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    torch.manual_seed(a.seed + rank)
    wb = None
    if rank == 0:
        a.out.mkdir()
        for k, v in HASHES.items():
            if (
                k.startswith("student/")
                and not k.endswith(".safetensors")
                and digest(a.root / k) != v
            ):
                raise ValueError(f"Unexpected student file {k}")
        meta = dict(
            vars(a),
            pair=PAIR,
            source=str(path),
            root=str(a.root),
            out=str(a.out),
            world_size=world,
            objective="full_cpt",
            train_sha256=digest(a.root / "train.npy"),
            test_sha256=digest(a.root / "test.npy"),
        )
        (a.out / "args.json").write_text(json.dumps(meta, indent=2))
        if not (a.smoke or a.no_wandb):
            import wandb

            wb = wandb.init(
                project="olmicro-oprd", name=a.out.name, dir=str(a.out), config=meta
            )
    dist.barrier()

    def log(row):
        if rank == 0:
            line = json.dumps(row, allow_nan=False)
            print(line, flush=True)
            with (a.out / "metrics.jsonl").open("a") as out:
                print(line, file=out)
            if wb:
                wb.log(row, step=row["step"])

    if rank != 0:
        dist.barrier()
    student = factory.from_pretrained(
        a.root / "student",
        local_files_only=True,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    if rank == 0:
        dist.barrier()
    load_model(student, str(path / "model.safetensors"), strict=True, device="cpu")
    student.cuda().requires_grad_(True)
    if (
        student.model.layers[0].linear_attn.chunk_gated_delta_rule.__name__
        == "torch_chunk_gated_delta_rule"
    ):
        raise RuntimeError("FLA unavailable")
    test = blocks(a.root)[rank::world].cuda()

    def validate():
        nll = evaluate(student, test)
        return dict(
            eval_nll=nll,
            delta_vs_d37=nll - D37,
            delta_vs_student=nll - STUDENT,
            gap_closed_pct=gap_closed(STUDENT, TEACHER, nll),
        )

    initial = validate()
    if abs(initial["delta_vs_d37"]) > 0.001:
        raise RuntimeError(f"D37 NLL mismatch {initial}")
    log(
        dict(
            step=0,
            initial_nll=initial["eval_nll"],
            teacher_nll=TEACHER,
            student_nll=STUDENT,
            **initial,
        )
    )
    model = DDP(
        student,
        device_ids=[local],
        broadcast_buffers=False,
        gradient_as_bucket_view=True,
    )
    params = list(student.parameters())
    masters = [torch.nn.Parameter(x.detach().float().clone()) for x in params]
    opt = torch.optim.AdamW(masters, lr=a.lr, weight_decay=0, fused=True)
    train = torch.from_numpy(np.load(a.root / "train.npy")).long()
    offsets = train_offsets(len(train), a.length, a.sequences, a.seed)
    start = time.monotonic()
    seen = 0
    for step, group in enumerate(offsets.split(a.batch), 1):
        tick = time.monotonic()
        windows = train[group[rank::world, None] + torch.arange(a.length + 1)].cuda()
        model.train()
        loss = cpt_backward(model, windows, a.micro)
        for x, m in zip(params, masters, strict=True):
            if x.grad is None:
                raise RuntimeError("Missing CPT gradient")
            m.grad = x.grad.float()
        norm = torch.nn.utils.clip_grad_norm_(masters, 1.0, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = lr = a.lr * min(step / 5, 1)
        opt.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for x, m in zip(params, masters, strict=True):
                x.copy_(m)
        dist.all_reduce(loss)
        seen += len(group)
        row = dict(
            step=step,
            loss=loss.item() / world,
            lr=lr,
            grad_norm=norm.item(),
            sequences=seen,
            targets=seen * a.length,
            step_seconds=time.monotonic() - tick,
        )
        if step in (1, 5, a.steps) or step % a.eval_every == 0:
            row.update(validate())
        row.update(
            elapsed_seconds=time.monotonic() - start,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        )
        log(row)
        if save_due(a, step):
            if rank == 0:
                save_step(student, a, step)
            dist.barrier()
    if wb:
        wb.finish()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
