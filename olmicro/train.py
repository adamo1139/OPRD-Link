"""Olmicro OPRD-Vanilla, arXiv:2606.06021v4 eq. 6. One model pair per rank."""

import argparse
import json
import os
import shutil
import sys
import time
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
def rollout(model, prefix, length):
    cache = None
    x = prefix
    generated = []
    for _ in range(length):
        out = model.model(x, use_cache=True, past_key_values=cache)
        cache = out.past_key_values
        if cache is None:
            raise RuntimeError("Missing rollout cache")
        logits = model.lm_head(out.last_hidden_state[:, -1]).float()
        # Gumbel-max from the complete categorical distribution at T=1.
        x = (logits - torch.empty_like(logits).exponential_().log()).argmax(
            1, keepdim=True
        )
        generated.append(x)
    suffix = torch.cat(generated, dim=1)
    return torch.cat([prefix, suffix], dim=1), response_mask(
        suffix, model.config.eos_token_id
    )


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
        for name in HASHES:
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
    export(student, a.root / "student", dest)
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
    starts = torch.randint(
        len(train) - a.prefix + 1,
        (a.steps, a.batch),
        generator=torch.Generator().manual_seed(a.seed),
    )[:, rank::world]
    t = evaluate(teacher, test)
    s = evaluate(student, test)
    log(
        dict(
            step=0,
            teacher_nll=t,
            initial_nll=s,
            eval_nll=s,
            gap_closed_pct=gap_closed(s, t, s),
            **geometry(student, teacher, test),
        )
    )
    seen = 0
    start = time.monotonic()
    for step, offset in enumerate(starts, 1):
        tick = time.monotonic()
        prefix = train[offset[:, None] + torch.arange(a.prefix)].cuda()
        student.eval()
        if a.smoke and step == 1:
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
        ids, mask = rollout(student, prefix, a.response)
        with torch.no_grad():
            targets = states(teacher.model, ids, a.prefix)
        student.train()
        objective.zero_grad(set_to_none=True)
        loss = objective(ids, mask, targets)
        loss.backward()
        del targets
        for model_p, master in zip(params, masters):
            if model_p.grad is None:
                raise RuntimeError("Missing backbone gradient")
            master.grad = model_p.grad.float()
        norm = nn.utils.clip_grad_norm_(masters, 1.0, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = lr = a.lr * min(1, step / a.warmup)
        opt.step()
        if a.smoke and step == 1:
            changed = torch.stack(
                [(p != m.bfloat16()).any() for p, m in zip(params, masters)]
            )
            if not changed.any().item():
                raise RuntimeError("No BF16 weights changed")
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for model_p, master in zip(params, masters):
                model_p.copy_(master)
        totals = torch.stack([loss.detach(), mask.sum().float()])
        dist.all_reduce(totals)
        mse, count = totals.tolist()
        seen += int(count)
        row = dict(
            step=step,
            oprd_mse=mse / world,
            lr=lr,
            grad_norm=norm.item(),
            response_tokens=seen,
            prompt_tokens=step * a.batch * a.prefix,
            step_seconds=time.monotonic() - tick,
        )
        if step in (1, 5, a.steps) or step % a.eval_every == 0:
            nll = evaluate(student, test)
            row.update(eval_nll=nll, gap_closed_pct=gap_closed(s, t, nll))
            row.update(geometry(student, teacher, test))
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
    if wb:
        wb.finish()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
