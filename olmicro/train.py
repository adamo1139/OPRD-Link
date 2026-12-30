"""Olmicro OPRD-Vanilla, arXiv:2606.06021v4 eq. 6. One model pair per rank."""

import argparse
import json
import os
import shutil
import sys
import time
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist, nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from prepare import PAIR, HASHES, digest


def response_mask(ids, eos):
    # Include the first EOS, exclude everything following it.
    ends = ids.eq(eos).long()
    return (ends.cumsum(1) - ends) == 0


def states(backbone, ids, start):
    # HF hidden_states[-1] can be post-norm. Capture the residual after each block.
    outputs = []

    def capture(module, inputs, out):
        outputs.append(out[:, start:])

    handles = [layer.register_forward_hook(capture) for layer in backbone.layers]
    try:
        backbone(ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    if len(outputs) != len(handles):
        raise RuntimeError("Missing or repeated block outputs")
    return outputs


def unit_rms(x):
    return x * x.square().mean(-1, keepdim=True).clamp_min(1e-12).rsqrt()


def vanilla(student, teacher, mask, normalized=False):
    # Per-response token mean, then equal weight for each layer and response.
    weights = mask.float() / mask.sum(1, keepdim=True)
    loss = []
    for s, t in zip(student, teacher, strict=True):
        if s.shape != t.shape or s.shape[:2] != mask.shape:
            raise ValueError("Mismatched representation shapes")
        s, t = s.float(), t.detach().float()
        if normalized:
            s, t = unit_rms(s), unit_rms(t)
        mse = (s - t).square().mean(-1)
        loss.append((mse * weights).sum(1).mean())
    return torch.stack(loss).mean()


class Objective(nn.Module):
    def __init__(self, backbone, normalized=False):
        super().__init__()
        self.backbone = backbone
        self.normalized = normalized

    def forward(self, ids, mask, targets):
        return vanilla(
            states(self.backbone, ids, ids.size(1) - mask.size(1)),
            targets,
            mask,
            self.normalized,
        )


@torch.no_grad()
def rollout(model, prefix, length, *, top16=False):
    cache = None
    x = prefix
    generated = []
    support = []
    for _ in range(length):
        out = model.model(x, use_cache=True, past_key_values=cache)
        cache = out.past_key_values
        if cache is None:
            raise RuntimeError("Missing rollout cache")
        logits = model.lm_head(out.last_hidden_state[:, -1]).float()
        if top16:
            support.append(logits.topk(16).indices)
        # Gumbel-max from the complete categorical distribution at T=1.
        x = (logits - torch.empty_like(logits).exponential_().log()).argmax(
            1, keepdim=True
        )
        generated.append(x)
    suffix = torch.cat(generated, dim=1)
    result = (
        torch.cat([prefix, suffix], dim=1),
        response_mask(suffix, model.config.eos_token_id),
    )
    return (*result, torch.stack(support, 1)) if top16 else result


def backward_batch(objective, teacher, ids, mask, prefix, micro):
    objective.zero_grad(set_to_none=True)
    total = torch.zeros((), device=ids.device)
    for i in range(0, len(ids), micro):
        x = ids[i : i + micro]
        with torch.no_grad():
            targets = states(teacher.model, x, prefix)
        with objective.no_sync() if i + micro < len(ids) else nullcontext():
            loss = objective(x, mask[i : i + micro], targets) * (len(x) / len(ids))
            loss.backward()
        total.add_(loss.detach())
        del targets
    return total


def d33_source(a):
    path = Path(a.from_d33)
    if path.name != "step_00100" or not (path / "checkpoint_complete").is_file():
        raise ValueError(f"Expected complete D33 step_00100 at {path}")
    cfg = json.loads((path.parent / "args.json").read_text())
    if (
        cfg["pair"] != PAIR
        or not cfg["normalized"]
        or cfg["smoke"]
        or cfg["steps"] != 100
        or any(cfg[k] != getattr(a, k) for k in ("seed", "prefix", "response"))
    ):
        raise ValueError("Incompatible D33 configuration")
    last = json.loads((path.parent / "metrics.jsonl").read_text().splitlines()[-1])
    if last["step"] != 100 or last["prompt_tokens"] != 100 * cfg["batch"] * a.prefix:
        raise ValueError("Incomplete D33 metrics")
    return last


def prompt_starts(a, train_size, base, skip):
    draws = torch.randint(
        train_size - a.prefix + 1,
        (skip + (a.steps - base) * a.batch,),
        generator=torch.Generator().manual_seed(a.seed),
    )
    return draws[skip:].view(-1, a.batch)


def readout_nll(student, teacher, test):
    from readouts import score

    # D33 and D35 freeze both S readout components.
    cases = ("DSS", "DTT", "DST", "DTS")
    values = score(dict(S=student.eval(), D=student, T=teacher.eval()), test, cases)
    totals = torch.stack(
        [values[k].sum() for k in cases] + [torch.tensor(len(test))]
    ).to(test.device)
    if dist.is_initialized():
        dist.all_reduce(totals)
    return dict(zip(cases, (totals[:-1] / totals[-1]).tolist(), strict=True))


def blocks(root):
    ids = torch.from_numpy(np.load(root / "test.npy")).long()
    windows = ids[: len(ids) // 512 * 512].view(-1, 512)
    assert len(windows) >= 128
    return torch.cat([windows[:64], windows[-64:]])


@torch.no_grad()
def evaluate(model, windows):
    model.eval()
    total = torch.zeros(2, dtype=torch.float64, device=windows.device)
    for x in windows.split(4):
        h = model.model(x, use_cache=False).last_hidden_state[:, :-1].flatten(0, 1)
        labels = x[:, 1:].flatten()
        for z, y in zip(h.split(256), labels.split(256)):
            total[0] += F.cross_entropy(model.lm_head(z).float(), y, reduction="sum")
            total[1] += y.numel()
    dist.all_reduce(total)
    value = (total[0] / total[1]).item()
    if not np.isfinite(value):
        raise FloatingPointError("Nonfinite evaluation loss")
    return value


def geometry_sums(s, t):
    s, t = s.float(), t.float()
    a = s.square().mean(-1)
    b = t.square().mean(-1)
    return torch.stack(
        [
            a.sum(),
            b.sum(),
            F.cosine_similarity(s, t, dim=-1).sum(),
            (s - t).square().mean(-1).sum(),
            (a.sqrt() - b.sqrt()).square().sum(),
            a.new_tensor(a.numel()),
        ]
    )


@torch.no_grad()
def geometry(student, teacher, windows):
    student.eval()
    teacher.eval()
    totals = torch.zeros(
        len(student.model.layers), 6, device=windows.device, dtype=torch.float64
    )
    for x in windows.split(4):
        left = states(student.model, x, 0)
        right = states(teacher.model, x, 0)
        for i, (s, t) in enumerate(zip(left, right, strict=True)):
            totals[i] += geometry_sums(s, t)
        del left, right
    if dist.is_initialized():
        dist.all_reduce(totals)
    metrics = {}
    for i, (a, b, cos, mse, radial, n) in enumerate(totals.tolist(), 1):
        layer = f"layer_{i:02d}"
        metrics[f"{layer}/student_rms"] = (a / n) ** 0.5
        metrics[f"{layer}/teacher_rms"] = (b / n) ** 0.5
        metrics[f"{layer}/rms_ratio"] = (a / max(b, 1e-30)) ** 0.5
        metrics[f"{layer}/cosine"] = cos / n
        metrics[f"{layer}/raw_mse"] = mse / n
        metrics[f"{layer}/radial_fraction"] = radial / max(mse, 1e-30)
    for name in ("rms_ratio", "cosine", "raw_mse"):
        metrics[f"geometry/{name}"] = sum(
            v for k, v in metrics.items() if k.endswith("/" + name)
        ) / len(totals)
    metrics["geometry/radial_fraction"] = (
        totals[:, 4].sum() / totals[:, 3].sum().clamp_min(1e-30)
    ).item()
    return metrics


def gap_closed(initial, teacher, current):
    if initial <= teacher:
        raise ValueError("Teacher must have lower initial NLL")
    return 100 * (initial - current) / (initial - teacher)


def export(student, source, dest):
    from safetensors.torch import save_file

    tmp = dest.with_suffix(".partial")
    tmp.mkdir()
    try:
        assets = (
            ("student/config.json", "student/tokenizer.json")
            if getattr(getattr(student, "config", None), "model_type", None) == "llama"
            else HASHES
        )
        for name in assets:
            if name.startswith("student/") and not name.endswith(".safetensors"):
                shutil.copyfile(source / Path(name).name, tmp / Path(name).name)
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in student.state_dict().items()},
            str(tmp / "model.safetensors"),
            metadata={"format": "pt"},
        )
        (tmp / "checkpoint_complete").touch()
        tmp.rename(dest)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def save_step(student, a, step):
    final = step == a.steps
    root = a.out if final else a.out / "rolling"
    root.mkdir(exist_ok=True)
    dest = root / f"step_{step:05d}"
    export(
        student,
        a.root / ("teacher" if getattr(a, "late_student", False) else "student"),
        dest,
    )
    if not final:
        pointer = root / ".latest.tmp"
        pointer.symlink_to(dest.name, target_is_directory=True)
        os.replace(pointer, root / "latest")
        previous = root / f"step_{step - a.rolling_every:05d}"
        if (previous / "checkpoint_complete").is_file():
            shutil.rmtree(previous)
    print("Saved", dest, flush=True)


def save_due(a, step):
    return not a.smoke and (
        step == a.steps or (a.rolling_every > 0 and step % a.rolling_every == 0)
    )


def load_transformers():
    # The shared torch site includes an incompatible optional HF kernels package.
    # USE_HUB_KERNELS=0 still constructs LayerRepository in Transformers 5.12.1.
    # Hide it in this worker only. FLA, Triton and torch kernels are independent.
    sys.modules["kernels"] = None
    sys.modules["torchaudio"] = (
        None  # Text only, avoid loading unrelated audio binaries.
    )
    from transformers import AutoModelForCausalLM
    from transformers.integrations import hub_kernels

    if hub_kernels._kernels_available:
        raise RuntimeError("Transformers imported hub kernels before Olmicro setup")
    return AutoModelForCausalLM


def transplant(student, teacher):
    # Reproduce TSTT exactly. D36 changed the table but kept student embed_norm.
    for dest, src in (
        (student.model.embed_tokens, teacher.model.embed_tokens),
        (student.model.norm, teacher.model.norm),
        (student.lm_head, teacher.lm_head),
    ):
        dest.load_state_dict(src.state_dict(), strict=True)
        dest.requires_grad_(False)


def finish_due(step, steps, remaining, mean_seconds):
    # Reserve time for final validation, serialization and shutdown.
    return step >= steps or remaining <= 90 + mean_seconds


def main():
    AutoModelForCausalLM = load_transformers()
    if sys.argv[1:] == ["--check-imports"]:
        from transformers import AutoConfig
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        folder = Path(os.environ["OL_ROOT"]) / "student"
        cfg = AutoConfig.from_pretrained(
            folder, trust_remote_code=True, local_files_only=True
        )
        cls = get_class_from_dynamic_module(
            cfg.auto_map["AutoModelForCausalLM"], folder, local_files_only=True
        )
        print("Olmicro imports OK", cls.__name__, flush=True)
        return
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--normalized", action="store_true")
    p.add_argument("--from-d33")
    p.add_argument("--teacher-io", action="store_true")
    p.add_argument(
        "--hours", type=float, default=0, help="Soft wall time budget, zero disables"
    )
    p.add_argument("--micro", type=int)
    p.add_argument("--probe", type=Path)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--prefix", type=int, default=128)
    p.add_argument("--response", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument(
        "--rolling-every",
        type=int,
        default=10,
        help="HF export interval, 0 disables rolling saves",
    )
    p.add_argument("--seed", type=int, default=221)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args()
    rank, world, local = [
        int(os.environ[k]) for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK")
    ]
    if (
        a.batch % world
        or min(a.steps, a.batch, a.response, a.warmup, a.eval_every) < 1
        or a.rolling_every < 0
        or a.prefix < 3
        or a.prefix + a.response > 8192
        or not 0 < a.lr < 1
    ):
        p.error("Check batch divisibility, lengths, steps and learning rate")
    if a.micro is None:
        a.micro = a.batch // world
    if a.micro < 1 or (a.from_d33 and (a.steps <= 100 or not a.normalized or a.probe)):
        p.error("Check microbatch or D33 continuation options")
    if a.teacher_io and (a.from_d33 or a.probe or not a.normalized):
        p.error("Teacher IO requires a fresh normalized run")
    if not 0 <= a.hours < float("inf"):
        p.error("Invalid time budget")
    deadline = None
    if a.hours and not a.smoke:
        origin = (
            float(os.environ.get("D37_START", time.time()))
            if a.teacher_io
            else time.time()
        )
        deadline = time.monotonic() + origin + a.hours * 3600 - time.time()
    source = d33_source(a) if a.from_d33 else None
    base = source["step"] if source else 0
    torch.cuda.set_device(local)
    dist.init_process_group(
        "nccl", timeout=timedelta(minutes=30), device_id=torch.device("cuda", local)
    )
    torch.manual_seed(a.seed + rank)
    wb = None
    meta = dict(vars(a), pair=PAIR, root=str(a.root), out=str(a.out), world_size=world)
    if a.probe:
        meta["probe"] = str(a.probe)
    if rank == 0:
        a.out.mkdir()
        (a.out / "args.json").write_text(json.dumps(meta, indent=2))
        for name, value in HASHES.items():
            if digest(a.root / name) != value:
                raise ValueError(f"Corrupt input {name}, rerun prepare")
        if not (a.smoke or a.probe or a.no_wandb):
            import wandb

            wb = wandb.init(
                project="olmicro-oprd", name=a.out.name, dir=str(a.out), config=meta
            )
    dist.barrier()

    def log(row):
        if rank == 0:
            line = json.dumps(row, allow_nan=False)
            print(
                json.dumps(
                    {k: v for k, v in row.items() if not k.startswith("layer_")}
                ),
                flush=True,
            )
            with (a.out / "metrics.jsonl").open("a") as f:
                print(line, file=f)
            if wb:
                wb.log(row, step=row["step"])

    def load(role):
        m = (
            AutoModelForCausalLM.from_pretrained(
                a.root / role,
                local_files_only=True,
                trust_remote_code=True,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            .cuda()
            .eval()
        )
        assert len(m.model.layers) == 15 and m.config.hidden_size == 1024
        kernel = m.model.layers[0].linear_attn.chunk_gated_delta_rule
        if kernel.__name__ == "torch_chunk_gated_delta_rule":
            raise RuntimeError("FLA unavailable, check the prepare environment")
        return m

    # Serialize creation of the Transformers dynamic module cache.
    if rank != 0:
        dist.barrier()
    student = load("student")
    teacher = load("teacher").requires_grad_(False)
    if rank == 0:
        dist.barrier()
    test = blocks(a.root)
    if a.smoke:
        test = test[:16]
    test = test[rank::world].cuda()
    if a.probe:
        from safetensors.torch import load_model

        t = evaluate(teacher, test)
        s = evaluate(student, test)
        log(
            dict(
                step=0,
                teacher_nll=t,
                eval_nll=s,
                gap_closed_pct=gap_closed(s, t, s),
                **geometry(student, teacher, test),
            )
        )
        load_model(
            student, str(a.probe / "model.safetensors"), strict=True, device="cpu"
        )
        current = evaluate(student, test)
        log(
            dict(
                checkpoint=str(a.probe),
                eval_nll=current,
                gap_closed_pct=gap_closed(s, t, current),
                **geometry(student, teacher, test),
            )
        )
        dist.destroy_process_group()
        return
    t = evaluate(teacher, test)
    s = evaluate(student, test)
    if source:
        from safetensors.torch import load_model

        load_model(
            student,
            str(Path(a.from_d33) / "model.safetensors"),
            strict=True,
            device="cpu",
        )
        torch.cuda.manual_seed(a.seed + rank + 100000)

    hybrid_start = None
    if a.teacher_io:
        transplant(student, teacher)

    def validation():
        metrics = geometry(student, teacher, test)
        if source:
            scores = readout_nll(student, teacher, test)
            metrics.update({"readout/" + k: v for k, v in scores.items()})
            metrics["last_cosine"] = metrics["layer_15/cosine"]
            nll = scores["DSS"]
        else:
            nll = evaluate(student, test)
        if a.teacher_io:
            metrics["last_cosine"] = metrics["layer_15/cosine"]
            metrics["hybrid_gap_closed_pct"] = gap_closed(
                hybrid_start if hybrid_start is not None else nll, t, nll
            )
            metrics["delta_vs_student"] = nll - s
        return dict(eval_nll=nll, gap_closed_pct=gap_closed(s, t, nll), **metrics)

    student.lm_head.requires_grad_(False)
    student.model.norm.requires_grad_(False)
    objective = DDP(
        Objective(student.model, normalized=a.normalized),
        device_ids=[local],
        broadcast_buffers=False,
        gradient_as_bucket_view=True,
    )
    params = [p for p in student.parameters() if p.requires_grad]
    # FP32 optimizer copies prevent small updates disappearing in BF16.
    masters = [nn.Parameter(t.detach().float().clone()) for t in params]
    opt = torch.optim.AdamW(masters, lr=a.lr, weight_decay=0, fused=True)
    train = torch.from_numpy(np.load(a.root / "train.npy")).long()
    if len(train) < a.prefix:
        raise ValueError("Insufficient training tokens")
    seen = source["response_tokens"] if source else 0
    prior = source["prompt_tokens"] if source else 0
    starts = prompt_starts(a, len(train), base, prior // a.prefix)[:, rank::world]
    initial = validation()
    if a.teacher_io:
        hybrid_start = initial["eval_nll"]
        if not a.smoke and abs(hybrid_start - 8.015477989025662) > 0.001:
            raise RuntimeError(f"D36 TSTT mismatch: {hybrid_start}")
        initial["hybrid_initial_nll"] = hybrid_start
    if source and not a.smoke and abs(initial["eval_nll"] - source["eval_nll"]) > 0.001:
        raise RuntimeError(
            f"D33 NLL mismatch: {initial['eval_nll']} vs {source['eval_nll']}"
        )
    log(
        dict(
            step=base,
            teacher_nll=t,
            initial_nll=s,
            response_tokens=seen,
            prompt_tokens=prior,
            **initial,
        )
    )
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    start = time.monotonic()
    for update, offset in enumerate(starts, 1):
        step = base + update
        tick = time.monotonic()
        prefix = train[offset[:, None] + torch.arange(a.prefix)].cuda()
        student.eval()
        if a.smoke and update == 1:
            with torch.no_grad():
                pre = student.model(prefix[:, :-1], use_cache=True)
                dec = student.model(
                    prefix[:, -1:], use_cache=True, past_key_values=pre.past_key_values
                )
                ref = student.model(prefix, use_cache=False).last_hidden_state[:, -1]
                cosine = F.cosine_similarity(
                    dec.last_hidden_state[:, -1].float(), ref.float()
                ).mean()
                print(
                    f"Rank {rank} cache vs full cosine {cosine.item():.6f}", flush=True
                )
                if not cosine.item() > 0.98:
                    raise RuntimeError("Cached decode disagrees with full forward")
                del pre, dec, ref
        events[0].record()
        ids, mask = rollout(student, prefix, a.response)
        events[1].record()
        student.train()
        loss = backward_batch(objective, teacher, ids, mask, a.prefix, a.micro)
        for model_p, master in zip(params, masters):
            if model_p.grad is None:
                raise RuntimeError("Missing backbone gradient")
            master.grad = model_p.grad.float()
        norm = nn.utils.clip_grad_norm_(masters, 1.0, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = lr = a.lr * min(1, update / a.warmup)
        opt.step()
        if a.smoke and update == 1:
            changed = torch.stack(
                [(p != m.bfloat16()).any() for p, m in zip(params, masters)]
            )
            if not changed.any().item():
                raise RuntimeError("No BF16 weights changed")
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for model_p, master in zip(params, masters):
                model_p.copy_(master)
        events[2].record()
        totals = torch.stack([loss.detach(), mask.sum().float()])
        dist.all_reduce(totals)
        mse, count = totals.tolist()
        times = torch.tensor(
            [events[i].elapsed_time(events[i + 1]) for i in range(2)], device=ids.device
        )
        dist.all_reduce(times, op=dist.ReduceOp.MAX)
        generation, training = (times / 1000).tolist()
        seconds = time.monotonic() - tick
        seen += int(count)
        row = dict(
            step=step,
            oprd_mse=mse / world,
            lr=lr,
            grad_norm=norm.item(),
            response_tokens=seen,
            prompt_tokens=prior + update * a.batch * a.prefix,
            step_seconds=seconds,
            rollout_seconds=generation,
            train_seconds=training,
            rollout_tokens_per_second=a.batch * a.response / generation,
            valid_tokens_per_second=count / seconds,
        )
        if deadline is not None:
            now = time.monotonic()
            mean_seconds = (now - start) / update
            remaining = deadline - now
            stop = torch.tensor(
                int(finish_due(step, a.steps, remaining, mean_seconds)),
                device=ids.device,
            )
            dist.broadcast(stop, src=0)
            row["eta_hours_to_steps"] = mean_seconds * (a.steps - step) / 3600
            row["budget_seconds_left"] = remaining
            if stop.item() and step < a.steps:
                row["time_limit_reached"] = True
                a.steps = step  # Trigger regular final eval and standalone export on every rank.
        if update in (1, 5) or step == a.steps or step % a.eval_every == 0:
            row.update(validation())
        row["elapsed_seconds"] = time.monotonic() - start
        row["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        log(row)
        if save_due(a, step):
            error = [None]
            if rank == 0:
                try:
                    save_step(student, a, step)
                except Exception as exc:
                    error[0] = repr(exc)
            dist.broadcast_object_list(error, src=0)
            if error[0] is not None:
                raise RuntimeError(f"Checkpoint failed at step {step}: {error[0]}")
        if step == a.steps:
            break
    if wb:
        wb.finish()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
