"""D38 full CPT and D39 offline representation distillation on Dolma."""

import argparse
import json
import os
import time
from datetime import timedelta
from pathlib import Path
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from safetensors.torch import load_model
import dolma
import eval_dolma
import late
import datadecide
from delta import DeltaKD, mapping
from flexkd import FlexKD, rank_features
from diloco import DiLoCo
from prepare import PAIR, HASHES, digest
from train import (
    states,
    vanilla,
    Objective,
    backward_batch,
    load_transformers,
    blocks,
    evaluate,
    gap_closed,
    save_due,
    save_step,
)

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


class NextTokenLoss(torch.nn.Module):
    def __init__(self, student):
        super().__init__()
        self.student = student

    def chunk(self, h, y):
        return F.cross_entropy(self.student.lm_head(h).float(), y, reduction="sum")

    def forward(self, part, targets=None):
        if targets is not None:
            ids = part[:, :-1].contiguous()
            return vanilla(
                states(self.student.model, ids, 0),
                targets,
                torch.ones_like(ids, dtype=torch.bool),
                normalized=False,
            )
        hidden = self.student.model(
            part[:, :-1].contiguous(), use_cache=False
        ).last_hidden_state.flatten(0, 1)
        labels = part[:, 1:].reshape(-1)
        losses = [
            checkpoint(self.chunk, h, y, use_reentrant=False, preserve_rng_state=False)
            for h, y in zip(hidden.split(256), labels.split(256), strict=True)
        ]
        return torch.stack(losses).sum() / labels.numel()


def cpt_backward(model, windows, micro, teacher=None):
    model.zero_grad(set_to_none=True)
    total = torch.zeros((), device=windows.device)
    for i in range(0, len(windows), micro):
        part = windows[i : i + micro]
        with (
            model.no_sync()
            if isinstance(model, DDP) and i + micro < len(windows)
            else nullcontext()
        ):
            targets = None
            if teacher is not None:
                with torch.no_grad():
                    targets = states(teacher.model, part[:, :-1].contiguous(), 0)
            loss = model(part, targets) * (len(part) / len(windows))
            del targets
            loss.backward()
            total.add_(loss.detach())
            del loss
    return total


def snapshot_rd(params):
    # DDP averages before this snapshot. DiLoCo keeps both gradients local.
    return [p.grad.detach().clone() if p.grad is not None else None for p in params]


def mix_gradients(params, masters, rd, share):
    def norm(gs):
        return torch.linalg.vector_norm(
            torch.stack(
                [
                    torch.linalg.vector_norm(g, dtype=torch.float32)
                    for g in gs
                    if g is not None
                ]
            )
        )

    rn = norm(rd)
    cn = norm([p.grad for p in params])
    if not (rn.item() > 0 and cn.item() > 0):
        raise RuntimeError("Zero or invalid gradient norm")
    # Keep CE weight one. Its share of the sum of weighted L2 norms is share.
    scale = (1 - share) / share * cn / rn
    alpha = scale.item()
    for p, m, g in zip(params, masters, rd, strict=True):
        if p.grad is None:
            raise RuntimeError("Missing CPT gradient")
        m.grad = (
            p.grad.float().clone() if p.grad.dtype == torch.float32 else p.grad.float()
        )
        if g is not None:
            m.grad.add_(g, alpha=alpha)
    return dict(
        rd_norm=rn.item(),
        ce_norm=cn.item(),
        rd_scale=scale.item(),
        grad_share_cpt=(cn / (cn + rn * scale)).item(),
    )


def scheduled_lr(peak, step, warmup_steps):
    return peak * min(step / warmup_steps, 1) if warmup_steps else peak


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--offline-rd", action="store_true")
    p.add_argument("--cpt-share", type=float, default=0.1)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sequences", type=int, default=dolma.COUNT)
    p.add_argument("--length", type=int, default=dolma.LENGTH)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--micro", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=221)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--dolma-windows", type=int, default=eval_dolma.EVAL_WINDOWS)
    p.add_argument("--rolling-every", type=int, default=50)
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--local-steps", type=int, default=0)
    p.add_argument("--outer-lr", type=float, default=0.7)
    p.add_argument("--outer-momentum", type=float, default=0.9)
    p.add_argument("--bench-steps", type=int, default=0)
    p.add_argument("--flex-kd", action="store_true")
    p.add_argument("--calibration", type=int, default=128)
    p.add_argument("--flex-alpha", type=float, default=0.05)
    p.add_argument("--late-student", action="store_true")
    p.add_argument("--link45", action="store_true")
    p.add_argument("--prefix", type=int, default=128)
    p.add_argument("--response", type=int, default=256)
    p.add_argument("--delta-map")
    p.add_argument("--debiased", action="store_true")
    p.add_argument("--delta-alpha", type=float, default=0.5)
    p.add_argument("--d48", choices=["control", "delta", "direct", "pca", "channels"])
    p.add_argument("--d50-a", type=Path, help="D49 run directory")
    p.add_argument(
        "--full-link-source", type=Path, help="Reuse D49 audit for full Link v0.2"
    )
    p.add_argument(
        "--white-geometry",
        choices=["v03", "v04", "v04-var", "v04-cov", "output", "v05", "v05-balanced"],
    )
    p.add_argument(
        "--link06",
        choices=[
            "diagonal",
            "ucka",
            "b",
            "c",
            "d55-c",
            "d56-a",
            "d56-b",
            "d56-c",
            "d57-b",
            "d57-channels",
        ],
    )
    p.add_argument("--budget-seconds", type=int, default=0)
    p.add_argument("--anchor-source", type=Path)
    p.add_argument("--ranking-source")
    p.add_argument("--channel-ablation")
    p.add_argument("--d62-source")
    p.add_argument("--cross-share", type=float)
    p.add_argument("--project-channels", action="store_true")
    p.add_argument("--feature-match", action="store_true")
    p.add_argument("--large-rollout", action="store_true")
    p.add_argument("--raw-oprd", action="store_true")
    p.add_argument("--simopd", action="store_true")
    p.add_argument("--functional70", choices=["delta", "state"])
    p.add_argument("--resume-d71", type=Path)
    p.add_argument("--resume-step", type=int, default=0)
    p.add_argument("--resume-end", type=int, default=2000)
    p.add_argument("--resume-targets", type=int, default=0)
    p.add_argument("--resume-sequences", type=int, default=0)
    p.add_argument("--mfu-peak-tflops", type=float, default=86.0)
    p.add_argument("--d51", action="store_true")
    p.add_argument("--adapter")
    p.add_argument("--geometry-weight", type=float, default=1.0)
    p.add_argument("--datadecide", action="store_true")
    p.add_argument("--calibrate-only", action="store_true")
    a = p.parse_args()
    if a.resume_d71:
        if not (
            datadecide.SIZE == "300m-38750"
            and a.d51
            and a.link06 == "d57-channels"
            and a.batch in (56, 64)
            and a.resume_sequences > 0
            and a.sequences
            == a.resume_sequences + (a.resume_end - a.resume_step) * a.batch
            and a.resume_end in (2000, 10000)
            and 0 < a.resume_step < a.resume_end
            and a.resume_step % 100 == 0
            and a.resume_targets >= 0
        ):
            p.error("Invalid D71 restart settings")
        a.resume_d71 = str(a.resume_d71.resolve(strict=True))
        if not (Path(a.resume_d71) / "checkpoint_complete").is_file():
            p.error("Incomplete D71 rolling checkpoint")
    elif a.resume_step or a.resume_targets or a.resume_sequences:
        p.error("Resume step and targets require a checkpoint")
    if sum(bool(x) for x in (a.raw_oprd, a.simopd, a.functional70)) > 1:
        p.error("Choose one distillation objective")
    if (a.raw_oprd or a.simopd or a.functional70) and not (
        a.datadecide
        and a.late_student
        and a.link45
        and not any(
            (
                a.d48,
                a.d51,
                a.link06,
                a.d62_source,
                a.cross_share,
                a.feature_match,
                a.adapter,
            )
        )
    ):
        p.error(
            "Raw OPRD requires DataDecide on-policy training without Link objectives"
        )
    if a.cross_share is not None and (
        not a.d62_source or a.cross_share not in (0.5, 0.8, 1.0)
    ):
        p.error("D63 requires D60 and a Cross share of 0.5, 0.8 or 1")
    if a.feature_match and (a.cross_share != 0.5 or not a.d62_source):
        p.error("Feature matching requires D60 and Cross share 0.5")
    if a.large_rollout and not a.feature_match:
        p.error("Large rollout requires feature matching")
    if a.project_channels and a.cross_share != 0.5:
        p.error("D63-D requires the D63-A balance before projection")
    if a.d62_source and not (
        a.d51
        and a.link06 == "d57-channels"
        and datadecide.SIZE == "300m-31250"
        and a.sequences == (51200 if a.large_rollout else 12800)
        and a.lr == 5e-6
        and a.eval_every == 50
        and not a.adapter
    ):
        p.error("D62/D63 requires the 200-step 31250 Channels experiment")
    if a.ranking_source and not (
        str(a.anchor_source) == a.ranking_source
        and (
            (
                a.link06 == "d55-c"
                and a.budget_seconds == 28800
                and a.sequences == 640000
            )
            or a.link06 in ("d56-b", "d56-c")
        )
    ):
        p.error("Expected D55-C long run with matching pilot calibration")
    if a.link06:
        import link06

        from night48 import CHANNEL_RUNS

        earlier_student = (
            a.d51
            and (
                a.d62_source
                or a.resume_d71
                or (datadecide.SIZE, a.sequences // 64) in CHANNEL_RUNS.values()
            )
            and a.link06 == "d57-channels"
            and (a.resume_d71 or a.sequences % 64 == 0)
            and a.lr == 5e-6
        )
        if not (
            (earlier_student or (a.d50_a and datadecide.SIZE == "300m"))
            and a.datadecide
            and a.calibration == 4096
            and (a.resume_d71 or a.batch == (256 if a.large_rollout else 64))
            and a.seed == 221
            and not a.channel_ablation
            and not a.smoke
        ):
            p.error("Link v0.6 requires a supported DataDecide 300M pair")
        if (
            not a.ranking_source
            and a.link06 in ("b", "c", "d55-c")
            and (not a.anchor_source or a.sequences != 3200 or a.budget_seconds)
        ):
            p.error("D54 B/C and D55-C require pilot anchors and 50 steps")
        if a.link06 in ("d56-b", "d56-c") and not a.ranking_source:
            p.error("D56 B/C require D55-C ranking")
        if a.link06 in ("d56-a", "d56-b", "d56-c") and (
            not a.anchor_source or a.sequences != 12800 or a.budget_seconds
        ):
            p.error("D56 requires D55-C anchors and 200 steps")
        if a.link06.startswith("d57-"):
            pilot = a.sequences == 12800 and a.lr == 2e-5
            d58 = a.link06 == "d57-channels" and a.sequences == 320000 and a.lr == 5e-6
            if (
                a.anchor_source
                or a.budget_seconds
                or not (pilot or d58 or earlier_student)
            ):
                p.error(
                    "Expected D57 (200 steps at 2e-5) or Channels at 5e-6 (D58 5000, D59 1000, D60 3000)"
                )
        if a.anchor_source:
            a.anchor_source = str(a.anchor_source.resolve(strict=True))
    elif a.anchor_source or a.budget_seconds:
        p.error("Link v0.6 options need --link06")
    if a.channel_ablation:
        import d48

        if not (
            a.channel_ablation
            in d48.ABLATIONS + d48.HIDDEN_ABLATIONS + d48.PCA_ABLATIONS
            and a.d50_a
            and a.sequences == 3200
            and a.calibration == 4096
            and datadecide.SIZE == "300m"
            and not a.smoke
        ):
            p.error(
                "Expected D51/D52/D53 ablation with D50-A calibration, 3200 sequences and the original pair"
            )
    if a.white_geometry:
        if not (
            a.datadecide
            and datadecide.SIZE == "300m"
            and a.late_student
            and a.link45
            and a.calibration == 288
        ) or any(
            (
                a.d48,
                a.d50_a,
                a.full_link_source,
                a.d51,
                a.adapter,
                a.calibrate_only,
                a.smoke,
            )
        ):
            p.error(
                "White Conditional needs the original D50 pair and 288 calibration sequences"
            )
    if a.full_link_source:
        if not (
            a.datadecide and datadecide.SIZE == "300m" and a.late_student and a.link45
        ) or any((a.d48, a.d50_a, a.d51, a.adapter, a.calibrate_only)):
            p.error("Full Link requires the D49 DataDecide 300M pair and its audit")
        a.full_link_source = str(a.full_link_source)
    if a.d51 and not (
        a.datadecide
        and datadecide.SIZE in datadecide.D51
        and a.d48 == "channels"
        and a.geometry_weight == 1
        and not a.d50_a
    ):
        p.error("D51 requires a new DataDecide pair and unit Channels weight")
    channels_head_norm = bool(a.d50_a or a.d51)
    if a.d50_a:
        if not (
            a.datadecide
            and a.d48 == "channels"
            and a.geometry_weight == 1
            and not a.adapter
        ):
            p.error("D50-A requires DataDecide Channels with unit weight")
        a.d50_a = str(a.d50_a)
    source_run = a.d62_source or a.full_link_source or a.d50_a
    if source_run:
        audit = json.loads((Path(source_run) / "audit/report.json").read_text())
        a.adapter = str(Path(audit["source"]) / "components.pt")
        a.adapter_sha256 = audit["adapter_sha256"]
    if (
        a.datadecide
        and not a.full_link_source
        and not a.white_geometry
        and not (
            a.late_student
            and a.link45
            and (
                a.raw_oprd
                or a.simopd
                or a.functional70
                or (bool(a.d48) != a.calibrate_only)
            )
        )
    ):
        p.error("DataDecide needs D49 calibration or a D48 geometry variant")
    if a.calibrate_only and not a.datadecide:
        p.error("Calibration-only is for D49")
    spec = datadecide if a.datadecide else late
    if a.d48 and not (
        a.link45
        and a.late_student
        and a.adapter
        and 0 < a.geometry_weight < float("inf")
    ):
        p.error("D48 needs late Link, D46 adapter and finite positive weight")
    if a.late_student and not a.link45:
        p.error("Late student requires Link")
    student_dir = spec.DIRECTORY if a.late_student else "student"
    if a.debiased and not a.delta_map:
        p.error("--debiased needs --delta-map")
    if a.delta_map and (a.flex_kd or not 0 <= a.delta_alpha < float("inf")):
        p.error("Invalid Delta CKA options")
    logit_kd = a.flex_kd or bool(a.delta_map)
    a.warmup_steps = (
        20
        if channels_head_norm
        or a.full_link_source
        or a.white_geometry
        or a.raw_oprd
        or a.simopd
        or a.functional70
        else (0 if logit_kd else 5)
    )
    if a.link45 and (
        logit_kd
        or a.offline_rd
        or a.prefix < 3
        or a.prefix > a.length
        or a.response < 1
        or a.prefix + a.response > 2048
        or a.calibration < 16
    ):
        p.error("Invalid D45 options")
    distilling = a.offline_rd or logit_kd or a.link45
    if a.local_steps and (
        a.local_steps < 1
        or not a.offline_rd
        or not 0 < a.outer_lr <= 2
        or not 0 <= a.outer_momentum < 1
        or a.eval_every % a.local_steps
        or a.rolling_every % a.local_steps
    ):
        p.error(
            "DiLoCo requires offline RD, valid outer settings and eval/save periods divisible by local steps"
        )
    if a.bench_steps:
        if a.smoke or a.bench_steps < 1 or (a.bench_steps + 2) * a.batch > a.sequences:
            p.error("Benchmark requires two warmup batches plus the measured batches")
        a.sequences = (a.bench_steps + 2) * a.batch
        a.no_wandb = True
    rank, world, local = [
        int(os.environ[k]) for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK")
    ]
    if (
        min(a.length, a.batch, a.micro, a.sequences, a.eval_every) < 1
        or a.batch % world
        or (not a.resume_d71 and a.sequences % world)
        or a.rolling_every < 0
        or not 0 < a.lr < 1
        or not 0 < a.cpt_share < 1
    ):
        p.error(
            "Check positive settings and divisibility of batch and sequences by world size"
        )
    if a.length != dolma.LENGTH or (a.sequences > dolma.COUNT and not a.link06):
        p.error(
            f"D38 requires length {dolma.LENGTH} and at most {dolma.COUNT} sequences"
        )
    if logit_kd or a.link45:
        if (
            a.offline_rd
            or a.local_steps
            or a.bench_steps
            or a.batch != world * a.micro
            or (not a.resume_d71 and a.sequences % a.batch)
            or (not a.resume_d71 and a.calibration % world)
            or not world
            <= a.calibration
            <= (4096 if a.channel_ablation or a.link06 else a.sequences)
            or not 0 <= a.flex_alpha < float("inf")
        ):
            p.error(
                "Logit KD needs one full microbatch/rank, whole batches, calibration divisible by world size and no other objectives"
            )
        if a.smoke and not a.link45:
            a.calibration = world
    mix, manifest = dolma.load(a.root, datadecide.TOK if a.datadecide else None)
    if a.delta_map:
        path = Path(a.delta_map).resolve(strict=True)
        a.delta_map = str(path)
        a.delta_map_sha256 = digest(path)
        order = mapping(path, manifest["sha256"], a.seed, a.sequences, a.debiased)
    if logit_kd or a.link45:
        # Select before smoke truncation to exclude the full training split.
        ids, _ = eval_dolma.heldout(
            len(mix),
            [dict(seed=221, sequences=4000, calibration=128) if a.link45 else vars(a)],
            max(eval_dolma.EVAL_WINDOWS, a.dolma_windows)
            if a.link45
            else a.dolma_windows,
            eval_dolma.EVAL_SEED,
        )
        if a.link45:
            import link45

            if a.dolma_windows < 1:
                p.error("Invalid Dolma window count")
            a.link_options = link45.OPTIONS
            if source_run:
                previous = Path(source_run) / "channels"
                cfg = json.loads((previous / "args.json").read_text())
                if (
                    audit["pair"] != spec.LATE_PAIR
                    or audit["dataset_sha256"] != manifest["sha256"]
                    or audit["options"] != a.link_options
                    or cfg["objective"]
                    != ("link06_d57-channels" if a.d62_source else "d49_channels")
                    or (
                        a.d62_source
                        and (
                            cfg["pair"] != spec.LATE_PAIR
                            or cfg["lr"] != a.lr
                            or cfg["steps"] != 3000
                        )
                    )
                    or cfg["dolma_eval_ids"] != ids.tolist()
                    or a.dolma_windows != len(ids)
                    or any(
                        cfg[k] != getattr(a, k)
                        for k in (
                            ("seed", "response", "calibration")
                            if a.large_rollout
                            else (
                                "seed",
                                "batch",
                                "micro",
                                "prefix",
                                "response",
                                "calibration",
                            )
                        )
                    )
                ):
                    raise ValueError(
                        f"Incompatible calibration, data or settings at {source_run}"
                    )
            reserved = ids
            ids = ids[: a.dolma_windows]
        if a.smoke:
            ids = ids[:world]
        a.dolma_eval_ids = ids.tolist()
        a.dolma_eval_seed = eval_dolma.EVAL_SEED
    if a.smoke:
        a.sequences = min(a.sequences, 2 * a.batch)
    a.steps = a.resume_end if a.resume_d71 else (a.sequences + a.batch - 1) // a.batch
    path = a.root / student_dir if distilling else a.root / "runs" / SOURCE
    if not distilling:
        check_source(path)
    factory = load_transformers()
    torch.cuda.set_device(local)
    dist.init_process_group(
        "nccl",
        device_id=torch.device("cuda", local),
        timeout=timedelta(hours=1) if a.link45 else None,
    )
    torch.manual_seed(a.seed + rank)
    wb = None
    if rank == 0:
        a.out.mkdir()
        hashes = (
            datadecide.verified(a.root)
            if a.datadecide
            else (late.LATE_HASHES if a.late_student else HASHES)
        )
        for k, v in hashes.items():
            if (
                (k.startswith("student/") or (distilling and k.startswith("teacher/")))
                and (distilling or not k.endswith(".safetensors"))
                and digest(a.root / k.replace("student/", student_dir + "/")) != v
            ):
                raise ValueError(f"Unexpected student file {k}")
        meta = dict(
            vars(a),
            pair=spec.LATE_PAIR if a.late_student else PAIR,
            source=str(path),
            root=str(a.root),
            out=str(a.out),
            world_size=world,
            objective="functional70_" + a.functional70
            if a.functional70
            else "simopd"
            if a.simopd
            else "oprd_vanilla_raw"
            if a.raw_oprd
            else f"datadecide_white_{a.white_geometry}_head_norm"
            if a.white_geometry
            else "datadecide_full_link_v02_top16"
            if a.full_link_source
            else "link06_" + a.link06
            if a.link06
            else "d51_channels_head_norm"
            if a.d51
            else "d53_ablation_" + a.channel_ablation
            if a.channel_ablation and a.channel_ablation in d48.PCA_ABLATIONS
            else "d52_ablation_" + a.channel_ablation
            if a.channel_ablation and a.channel_ablation in d48.HIDDEN_ABLATIONS
            else "d51_ablation_" + a.channel_ablation
            if a.channel_ablation
            else "d50_a_channels_head_norm"
            if a.d50_a
            else ("d49_" if a.datadecide else "d48_") + a.d48
            if a.d48
            else "link_v02_top16"
            if a.link45
            else "delta_cka_reverse_kl"
            if a.delta_map
            else "flexkd_reverse_kl"
            if a.flex_kd
            else "offline_raw_mse_rd_cpt"
            if a.offline_rd
            else "full_cpt",
            dataset=manifest,
            train_sha256=manifest["sha256"],
            test_sha256=digest(a.root / "test.npy"),
        )
        if a.white_geometry:
            import white_dd

            meta["link_options"] = dict(
                white_dd.OPTIONS,
                head_weight=link45.OPTIONS["head_weight"],
                final_norm_weight=1,
                embedding_weight=0,
                top16_weight=0,
                local_backward=a.white_geometry == "v03",
                relative_cov_schedule=a.white_geometry in ("v05", "v05-balanced"),
                balance_blocks=a.white_geometry == "v05-balanced",
            )
        if channels_head_norm:
            meta["link_options"] = dict(
                a.link_options, embedding_weight=0, final_norm_weight=1, top16_weight=0
            )
        if a.link06:
            meta["link_options"] = dict(
                dim=1024 if a.link06 == "d56-a" else 256,
                anchors=1024,
                groups=4,
                channel=8,
                head_weight=50,
                final_norm_weight=1,
                depth_prior=0.25,
                temperature=0.05,
                hidden_loss="full-pca"
                if a.link06 == "d56-a"
                else "gradient-pca"
                if a.link06 in ("d55-c", "d56-b", "d56-c")
                else "pca-random"
                if a.link06 == "c"
                else "anchors",
                final_loss="direct" if a.link06 == "b" else "anchors",
                top_layers=3 if a.link06 == "ucka" else 1,
            )
        if a.link06 in ("d56-b", "d56-c"):
            import d56

            meta["link_options"].update(
                cross_weight=d56.CROSS_WEIGHT if a.link06 == "d56-b" else 0,
                refresh_every=d56.REFRESH if a.link06 == "d56-c" else 0,
            )
        if a.link06 in ("d57-b", "d57-channels"):
            import d56

            meta["link_options"] = dict(
                cross_weight=d56.CROSS_WEIGHT,
                relation_anchors=link45.OPTIONS["relation_anchors"],
                relation_active=link45.OPTIONS["relation_active"],
                head_weight=0,
                final_norm_weight=0,
                hidden_loss=None,
            )
            if a.link06 == "d57-channels":
                meta["link_options"].update(
                    hidden_loss="pca-random", dim=256, groups=4, channel=8
                )
        if a.d62_source:
            import d62

            if a.cross_share is None:
                meta["link_options"].update(
                    selection="teacher_gradient", ranking_windows=128
                )
            else:
                import d63

                meta["link_options"].update(
                    selection="variance",
                    cross_weight=1.0 if a.cross_share == 1 else "dynamic",
                    project_channels=a.project_channels,
                    cross_share=a.cross_share,
                    max_cross_weight=d63.MAX_WEIGHT,
                )
                if a.cross_share == 1:
                    meta["link_options"].update(hidden_loss=None, selection=None)
            baseline = d62.reference(previous, a.steps, a.dolma_eval_ids)
        (a.out / "args.json").write_text(json.dumps(meta, indent=2))
        if not (a.smoke or a.no_wandb):
            import wandb

            wb = wandb.init(
                project="datadecide-oprd" if a.datadecide else "olmicro-oprd",
                name=a.out.parent.name
                if a.d51 and a.link06 and not a.d62_source
                else a.out.name,
                dir=str(a.out),
                config=meta,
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
        a.root / student_dir,
        local_files_only=True,
        trust_remote_code=not a.datadecide,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    teacher = None
    if distilling:
        teacher = (
            factory.from_pretrained(
                a.root / "teacher",
                local_files_only=True,
                trust_remote_code=not a.datadecide,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            .cuda()
            .eval()
            .requires_grad_(False)
        )
    else:
        load_model(student, str(path / "model.safetensors"), strict=True, device="cpu")
    if rank == 0:
        dist.barrier()
    student.cuda().requires_grad_(True)
    if (
        not a.datadecide
        and student.model.layers[0].linear_attn.chunk_gated_delta_rule.__name__
        == "torch_chunk_gated_delta_rule"
    ):
        raise RuntimeError("FLA unavailable")
    test = blocks(a.root)[rank::world].cuda()

    if logit_kd or a.link45:
        held = torch.from_numpy(mix[ids[rank::world].numpy()]).to("cuda", torch.long)

        def dolma_values(net):
            return eval_dolma.gather_nll(net, held, len(ids), rank, world)

        reference = dolma_values(student)
        teacher_rows = dolma_values(teacher)
        teacher_dolma = teacher_rows.mean().item()
        if a.late_student and rank == 0:
            print(
                "Dolma student minus teacher, paired SE",
                (reference - teacher_rows).mean().item(),
                (reference - teacher_rows).std().item() / len(reference) ** 0.5,
                flush=True,
            )
    student_nll = evaluate(student, test) if a.late_student else STUDENT

    teacher_nll = evaluate(teacher, test) if a.datadecide else TEACHER

    def validate(initial_step=False):
        nll = (
            student_nll if initial_step and a.late_student else evaluate(student, test)
        )
        result = dict(
            eval_nll=nll,
            delta_vs_student=nll - student_nll,
        )
        if not a.late_student:
            result["delta_vs_d37"] = nll - D37
        if student_nll > teacher_nll:
            result["gap_closed_pct"] = gap_closed(student_nll, teacher_nll, nll)

        if logit_kd or a.link45:
            current = reference if initial_step else dolma_values(student)
            result.update(eval_dolma.dolma_metrics(current, reference, teacher_dolma))
            if (
                a.raw_oprd
                or a.simopd
                or a.functional70
                or a.d48
                or a.full_link_source
                or a.white_geometry
            ) and rank == 0:
                if a.d62_source:
                    result.update(
                        d62.compare(
                            baseline, 0 if initial_step else step, nll, current.tolist()
                        )
                    )
                with (a.out / "windows.jsonl").open("a") as f:
                    print(json.dumps(current.tolist(), allow_nan=False), file=f)
        return result

    initial = validate(initial_step=True)
    if (
        not a.late_student
        and abs(initial["eval_nll"] - (STUDENT if distilling else D37)) > 0.001
    ):
        raise RuntimeError(f"Initial NLL mismatch {initial}")
    if (
        not a.datadecide
        and teacher is not None
        and abs(evaluate(teacher, test) - TEACHER) > 0.001
    ):
        raise RuntimeError("Teacher NLL mismatch")
    log(
        dict(
            step=0,
            initial_nll=initial["eval_nll"],
            teacher_nll=teacher_nll,
            student_nll=student_nll,
            **initial,
        )
    )
    if a.resume_d71:
        load_model(
            student,
            str(Path(a.resume_d71) / "model.safetensors"),
            strict=True,
            device="cuda",
        )
        resumed = validate()
        log(dict(step=a.resume_step, resumed_from=a.resume_d71, **resumed))
        if rank == 0:
            print(
                f"Restarting after step {a.resume_step}; new optimizer and {a.warmup_steps}-step warmup",
                flush=True,
            )
    train = torch.from_numpy(mix)
    offsets = torch.randperm(
        len(train), generator=torch.Generator().manual_seed(a.seed)
    )
    if a.link45:
        count = max(a.sequences, a.calibration)
        if a.raw_oprd or a.simopd or a.functional70:
            import link06
        offsets = (
            link06.prompts(offsets, reserved, count, a.seed)
            if a.link06 or a.raw_oprd or a.simopd or a.functional70
            else link45.training_ids(offsets, reserved, count)
        )
        if rank == 0:
            (a.out / "prompt_ids.json").write_text(json.dumps(offsets.tolist()))
        if source_run:
            prior = json.loads((previous / "prompt_ids.json").read_text())
            if a.d62_source and len(prior) < len(offsets):
                raise ValueError("D60 prompt list truncated")
            if a.link06:
                prior = prior[: min(len(offsets), len(prior))]
            if a.channel_ablation:
                if len(prior) < a.sequences:
                    raise ValueError("Incomplete D49 prompt list")
                prior = prior[: a.sequences]
            if offsets[: len(prior)].tolist() != prior:
                raise ValueError("D49 training prompts changed")
        if a.functional70:
            import functional70

            adapter = functional70.Objective(student, a.functional70)
        elif a.simopd:
            import sim69

            adapter = sim69.Objective(student.model)
        elif a.raw_oprd:
            adapter = Objective(student.model, normalized=False)
        elif a.white_geometry:
            import white_dd

            adapter = white_dd.prepare(
                student, teacher, train[offsets[: a.calibration]], a, rank
            )
        elif a.d48 or a.full_link_source:
            import d48

            adapter = d48.prepare(
                student,
                a.root,
                Path(a.adapter),
                a.d48,
                a.geometry_weight,
                d50_a=channels_head_norm,
                ablation=a.channel_ablation,
                seed=a.seed,
            )
            expected = a.adapter_sha256 if source_run else os.environ["D48_SHA"]
            if any(
                side["digest"] != expected for side in (adapter.left, adapter.right)
            ):
                raise ValueError("Adapter changed after audit")
            if a.link06 in ("d57-b", "d57-channels"):
                adapter.left["link06_mode"] = (
                    "d57-b" if a.cross_share == 1 else a.link06
                )
                if a.link06 == "d57-channels":
                    d48.random_groups(adapter.left, a.seed, ("hidden",))
                    if a.feature_match:
                        import match66

                        match66.configure(
                            adapter, teacher, train[offsets[:96]], a, rank, world
                        )
                    if a.d62_source and a.cross_share is None:
                        import flex55

                        if rank == 0:
                            print(
                                "D62 ranking 1024 PCA directions per block on 128 training windows",
                                flush=True,
                            )
                        flex55.configure(
                            adapter,
                            teacher,
                            train[offsets[: a.calibration]],
                            a,
                            rank,
                            world,
                        )
            elif a.link06:
                link06.prepare(adapter, teacher, train[offsets[:192]], a, rank)
                if a.link06 == "d56-a":
                    import pca53

                    full = pca53.wide(
                        adapter,
                        teacher,
                        train[offsets[: a.calibration]],
                        a,
                        rank,
                        world,
                    )
                    if (
                        rank == 0
                        and (a.out / "pca.sha256").read_text().strip()
                        != (Path(a.anchor_source) / "pca.sha256").read_text().strip()
                    ):
                        raise ValueError("D55-C PCA cache changed")
                    pca53.configure(adapter, "wide1024", a.seed, full)
                if a.link06 in ("d55-c", "d56-b", "d56-c"):
                    import flex55

                    flex55.configure(
                        adapter,
                        teacher,
                        train[offsets[: a.calibration]],
                        a,
                        rank,
                        world,
                    )
                if a.link06 == "d56-c":
                    import d56

                    contexts = d56.init_refresh(
                        adapter, teacher, train[offsets[:128]], a, rank
                    )
                    dist.barrier()
            if a.channel_ablation in d48.PCA_ABLATIONS:
                import pca53

                full = None
                if a.channel_ablation.startswith("wide"):
                    full = pca53.wide(
                        adapter,
                        teacher,
                        train[offsets[: a.calibration]],
                        a,
                        rank,
                        world,
                    )
                pca53.configure(adapter, a.channel_ablation, a.seed, full)
                del full
        else:
            adapter = link45.prepare(
                student, teacher, train[offsets[: a.calibration]], a, rank, world
            )
        if a.calibrate_only:
            dist.destroy_process_group()
            return
        torch.cuda.empty_cache()
    offsets = offsets[: a.sequences]
    if a.resume_d71:
        resume_parent = Path(a.resume_d71).parent
        resume_folder = (
            resume_parent.parent if resume_parent.name == "rolling" else resume_parent
        )
        original_prompts = json.loads((resume_folder / "prompt_ids.json").read_text())
        overlap = min(len(offsets), len(original_prompts))
        if (
            overlap < a.resume_sequences
            or offsets[:overlap].tolist() != original_prompts[:overlap]
        ):
            raise ValueError("D71 original prompt order differs or is incomplete")
        offsets = offsets[a.resume_sequences :]
    model = (
        adapter
        if a.link45
        else DeltaKD(student, order.cuda(), a.debiased)
        if a.delta_map
        else FlexKD(student)
        if a.flex_kd
        else NextTokenLoss(student)
    )
    if not a.local_steps:
        model = DDP(
            model,
            device_ids=[local],
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
            find_unused_parameters=a.offline_rd
            or a.raw_oprd
            or a.simopd
            or bool(a.functional70),
        )
    params = list(student.parameters())
    masters = [torch.nn.Parameter(x.detach().float().clone()) for x in params]
    opt = (
        torch.optim.Adam(masters, lr=a.lr, weight_decay=1e-6, fused=True)
        if logit_kd
        else torch.optim.AdamW(masters, lr=a.lr, weight_decay=0, fused=True)
    )
    outer = (
        DiLoCo(masters, a.local_steps, a.outer_lr, a.outer_momentum)
        if a.local_steps
        else None
    )
    if a.flex_kd:
        calibration = train[offsets[: a.calibration][rank::world]].to(
            device="cuda", dtype=torch.long
        )
        order, scores = rank_features(
            teacher, calibration, student.lm_head.weight.size(1)
        )
        if rank == 0:
            (a.out / "ranking.json").write_text(
                json.dumps(
                    dict(order=order.tolist(), scores=scores.tolist()), allow_nan=False
                )
            )
            print(
                f"Flex-KD calibrated on {a.calibration} windows, selected {len(order)} features",
                flush=True,
            )
    bank = None
    if a.simopd:
        # Distinct warmup prompts from the same training pool, outside the 200 batches.
        warm_ids = link06.prompts(
            torch.randperm(len(train), generator=torch.Generator().manual_seed(a.seed)),
            reserved,
            a.sequences + a.batch,
            a.seed,
        )[a.sequences :]
        warm = train[warm_ids[rank::world]].to(device="cuda", dtype=torch.long)
        student.eval()
        with torch.no_grad():
            tokens, valid = link45.rollout(
                student, warm[:, : a.prefix].contiguous(), a.response
            )
            sv, tv = [], []
            for i in range(0, len(tokens), 4):
                part, mask = tokens[i : i + 4], valid[i : i + 4]
                sv.append(
                    sim69.response_vectors(
                        student.model(part, use_cache=False).last_hidden_state, mask
                    )
                )
                tv.append(sim69.teacher_vectors(teacher, part, mask))
            bank = sim69.append_bank(None, torch.cat(sv), torch.cat(tv))
        if rank == 0:
            print(
                f"SimOPD bank ready: {len(bank[0])} paired warmup responses", flush=True
            )
    start = time.monotonic()
    seen = a.resume_sequences
    response_total = a.resume_targets
    best_step, best_nll, first_hit = 0, float("inf"), None
    if a.link06:
        goal = teacher_dolma + 0.2 * (reference.mean().item() - teacher_dolma)
        if rank == 0:
            print("Target Dolma NLL", goal, flush=True)
    for step, group in enumerate(offsets.split(a.batch), a.resume_step + 1):
        if a.bench_steps and step == 3:
            torch.cuda.synchronize()
            dist.barrier()
            bench_start = time.monotonic()
            bench_sync = 0.0
        tick = time.monotonic()
        windows = train[group[rank::world]].to(device="cuda", dtype=torch.long)
        model.train()
        extra = {}
        if a.link45:
            student.eval()
            if a.link06 == "d56-c" and step > 1 and (step - 1) % d56.REFRESH == 0:
                extra["anchor_cosine_vs_initial"] = d56.refresh(adapter, contexts, rank)
                extra["anchors_from_step"] = step - 1
            if a.large_rollout and step == 1 and rank == 0:
                print(
                    "D67 phase: generating 32 concurrent rollouts per GPU", flush=True
                )
            if a.raw_oprd or a.simopd or a.functional70:
                tokens, valid = link45.rollout(
                    student, windows[:, : a.prefix].contiguous(), a.response
                )
                support = None
            else:
                tokens, valid, support = link45.rollout(
                    student, windows[:, : a.prefix].contiguous(), a.response, top16=True
                )
            if a.large_rollout and step == 1 and rank == 0:
                print(
                    "D67 phase: training forward/backward in microbatches of 4",
                    flush=True,
                )
            model.train()
            model.zero_grad(set_to_none=True)
            if a.functional70:
                # Identical deterministic sample on every rank and step. Uniform
                # vocabulary subsampling is a restricted softmax, not full-vocab KL.
                vocab = student.lm_head.weight.shape[0]
                generator = torch.Generator().manual_seed(a.seed + 70)
                sampled = (
                    torch.randperm(vocab, generator=generator)[: min(256, vocab)]
                    .sort()
                    .values.to(tokens.device)
                )
                objective = torch.zeros((), device=tokens.device)
                for i in range(len(tokens)):
                    part, mask = tokens[i : i + 1], valid[i : i + 1]
                    with torch.no_grad():
                        target = functional70.capture(
                            teacher, part, a.prefix, sampled, False
                        )
                    with model.no_sync() if i + 1 < len(tokens) else nullcontext():
                        chunk = model(part, mask, target, sampled) / len(tokens)
                        chunk.backward()
                    objective.add_(chunk.detach())
                    del target, chunk
                for x, m in zip(params, masters, strict=True):
                    m.grad = x.grad.float() if x.grad is not None else None
                model.zero_grad(set_to_none=True)
                count = valid.sum().detach().float()
                dist.all_reduce(count)
                info = {
                    "functional_loss": objective.detach(),
                    "response_tokens": count / world,
                    "sampled_vocab": torch.tensor(
                        float(len(sampled)), device=tokens.device
                    ),
                    "sampled_vocab_fraction": torch.tensor(
                        len(sampled) / vocab, device=tokens.device
                    ),
                }
            elif a.simopd:
                vectors_s, vectors_t = [], []
                objective = torch.zeros((), device=tokens.device)
                for i in range(0, len(tokens), 4):
                    part, mask = tokens[i : i + 4], valid[i : i + 4]
                    tv = sim69.teacher_vectors(teacher, part, mask)
                    with model.no_sync() if i + 4 < len(tokens) else nullcontext():
                        chunk_loss, sv = model(part, mask, tv, *bank)
                        weighted = chunk_loss * (len(part) / len(tokens))
                        weighted.backward()
                    objective.add_(weighted.detach())
                    vectors_s.append(sv)
                    vectors_t.append(tv)
                bank = sim69.append_bank(
                    bank, torch.cat(vectors_s), torch.cat(vectors_t)
                )
                for x, m in zip(params, masters, strict=True):
                    m.grad = x.grad.float() if x.grad is not None else None
                model.zero_grad(set_to_none=True)
                count = valid.sum().detach().float()
                dist.all_reduce(count)
                info = {
                    "simopd_kl": objective.detach(),
                    "response_tokens": count / world,
                    "bank_size": torch.tensor(
                        float(len(bank[0])), device=tokens.device
                    ),
                }
            elif a.raw_oprd:
                objective = backward_batch(model, teacher, tokens, valid, a.prefix, 4)
                for x, m in zip(params, masters, strict=True):
                    m.grad = x.grad.float() if x.grad is not None else None
                model.zero_grad(set_to_none=True)
                count = valid.sum().detach().float()
                dist.all_reduce(count)
                info = {
                    "oprd_mse": objective.detach(),
                    "response_tokens": count / world,
                }
            elif a.cross_share is not None:
                import d63

                # DDP's normal backward reducer would mix the terms too early.
                with model.no_sync():
                    if a.large_rollout:
                        rows = link45.records(tokens, valid)
                        indices = support[valid]
                        samples = link45.endpoint_ids(
                            rows, indices, adapter.vocab, adapter.opts, a.seed + step
                        )

                        def chunks():
                            for start in range(0, len(tokens), 4):
                                stop = start + 4
                                yield model(
                                    teacher,
                                    tokens[start:stop],
                                    valid[start:stop],
                                    support[start:stop],
                                    a.seed + step,
                                    raw_terms=True,
                                    samples=samples,
                                )

                        terms = chunks()
                    else:
                        terms = iter(
                            [
                                model(
                                    teacher,
                                    tokens,
                                    valid,
                                    support,
                                    a.seed + step,
                                    raw_terms=True,
                                )
                            ]
                        )
                    objective, info = d63.balanced_chunks(
                        terms,
                        params,
                        masters,
                        valid,
                        a.cross_share,
                        project=a.project_channels,
                    )
                    del terms
            else:
                objective, info = model(teacher, tokens, valid, support, a.seed + step)
                objective.backward()
                if (
                    channels_head_norm or a.full_link_source or a.white_geometry
                ) and step == 1:
                    missing = [
                        k
                        for k, p in student.named_parameters()
                        if not p.requires_grad or p.grad is None
                    ]
                    if missing:
                        raise RuntimeError(f"Missing distillation gradients: {missing}")
                    if rank == 0:
                        print(
                            "Distillation gradients present for all student parameters",
                            flush=True,
                        )
                for x, m in zip(params, masters, strict=True):
                    m.grad = x.grad.float()
            model.zero_grad(set_to_none=True)
            values = torch.stack([objective.detach(), *info.values()])
            dist.all_reduce(values)
            loss = values[0]
            extra.update(zip(info, (values[1:] / world).tolist(), strict=True))
            if a.white_geometry in ("v05", "v05-balanced"):
                adapter.record_var(extra, step)
            del objective, info
        elif logit_kd:
            model.zero_grad(set_to_none=True)
            if a.delta_map:
                feature, kl = model(windows, teacher)
                alpha = a.delta_alpha
            else:
                feature, kl = model(windows, teacher, order)
                alpha = a.flex_alpha
            (kl + alpha * feature).backward()
            for x, m in zip(params, masters, strict=True):
                m.grad = x.grad.float()
            model.zero_grad(set_to_none=True)
            metrics = torch.stack([feature.detach(), kl.detach()])
            dist.all_reduce(metrics)
            loss = metrics[1] + alpha * metrics[0]
            extra["delta_loss" if a.delta_map else "flex_sum"] = (
                metrics[0].item() / world
            )
            extra["reverse_kl"] = metrics[1].item() / world
            if a.delta_map:
                extra["delta_cka"] = 1 - extra["delta_loss"]
            del feature, kl
        elif teacher is not None:
            rd_loss = cpt_backward(model, windows, a.micro, teacher)
            rd = snapshot_rd(params)
            ce_loss = cpt_backward(model, windows, a.micro)
            extra = mix_gradients(params, masters, rd, a.cpt_share)
            del rd
            if outer:
                model.zero_grad(set_to_none=True)
            else:
                dist.all_reduce(rd_loss)
                dist.all_reduce(ce_loss)
            divisor = 1 if outer else world
            extra.update(
                rd_mse=rd_loss.item() / divisor, cpt_nll=ce_loss.item() / divisor
            )
            loss = ce_loss + extra["rd_scale"] * rd_loss
        else:
            loss = cpt_backward(model, windows, a.micro)
            for x, m in zip(params, masters, strict=True):
                if x.grad is None:
                    raise RuntimeError("Missing CPT gradient")
                m.grad = x.grad.float()
            dist.all_reduce(loss)
        norm = torch.nn.utils.clip_grad_norm_(masters, 1.0, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = lr = scheduled_lr(
            a.lr, step - a.resume_step, a.warmup_steps
        )
        opt.step()
        opt.zero_grad(set_to_none=True)
        if outer:
            warm = 2 if a.bench_steps else 0
            if step == warm or (step > warm and outer.due(step - warm, a.steps - warm)):
                torch.cuda.synchronize()
                t = time.monotonic()
                outer.sync()
                torch.cuda.synchronize()
                seconds = time.monotonic() - t
                extra.update(outer_seconds=seconds, outer_step=outer.updates)
                if a.bench_steps and step > warm:
                    bench_sync += seconds
        with torch.no_grad():
            for x, m in zip(params, masters, strict=True):
                x.copy_(m)
        seen += len(group)
        if a.link45:
            response_total += int(extra["response_tokens"])
        if a.feature_match:
            torch.cuda.synchronize()
        row = dict(
            step=step,
            loss=loss.item() / (1 if outer else world),
            **extra,
            lr=lr,
            grad_norm=norm.item(),
            sequences=seen,
            targets=response_total if a.link45 else seen * a.length,
            step_seconds=time.monotonic() - tick,
            eta_hours=(time.monotonic() - start)
            / (step - a.resume_step)
            * (a.steps - step)
            / 3600,
        )
        if a.feature_match:
            import mfu

            gpu_name = torch.cuda.get_device_name(local)
            peak = a.mfu_peak_tflops
            if peak is not None:
                transformer_parameters = sum(
                    p.numel() for p in student.model.layers.parameters()
                )
                flop, utilization = mfu.estimate(
                    student.config,
                    transformer_parameters,
                    student.config.vocab_size,
                    a.prefix,
                    a.response,
                    len(group),
                    row["step_seconds"],
                    world,
                    peak,
                )
                row.update(
                    mfu_estimate=utilization,
                    mfu_estimate_pct=100 * utilization,
                    estimated_model_flops=flop,
                    mfu_peak_tflops_per_gpu=peak,
                )
            elif step == 1 and rank == 0:
                print(
                    "MFU unavailable for GPU",
                    gpu_name,
                    "set --mfu-peak-tflops",
                    flush=True,
                )
        if a.bench_steps and step == a.steps:
            torch.cuda.synchronize()
            dist.barrier()
            duration = time.monotonic() - bench_start
            row.update(
                bench_seconds=duration,
                bench_outer_seconds=bench_sync,
                bench_tokens_per_second=a.bench_steps * a.batch * a.length / duration,
            )
        if a.budget_seconds:
            elapsed = time.monotonic() - start
            stop = torch.tensor(
                int(rank == 0 and link06.timed_stop(elapsed, a.budget_seconds)),
                device="cuda",
            )
            dist.broadcast(stop, src=0)
            row["budget_seconds_left"] = max(0, a.budget_seconds - elapsed)
            row["eta_hours"] = min(row["eta_hours"], row["budget_seconds_left"] / 3600)
            if stop.item():
                a.steps = step
                row.update(time_limit_reached=True, eta_hours=0.0)
        early = step == a.local_steps if outer else step in (1, 5)
        if not a.bench_steps and (early or step == a.steps or step % a.eval_every == 0):
            row.update(validate())
            if a.link06:
                nll = row["dolma_nll"]
                if nll <= goal and first_hit is None:
                    first_hit = step
                if nll < best_nll:
                    if a.budget_seconds:
                        if rank == 0:
                            link06.save_best(student, a, step, best_step)
                        dist.barrier()
                    best_step, best_nll = step, nll
                row.update(
                    target_nll=goal,
                    best_step=best_step,
                    best_dolma_nll=best_nll,
                    target_ever_reached=first_hit is not None,
                )
        row.update(
            elapsed_seconds=time.monotonic() - start,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        )
        log(row)
        if not a.bench_steps and save_due(a, step):
            if rank == 0:
                save_step(student, a, step)
            dist.barrier()
        if step == a.steps:
            break
    if a.link06 and rank == 0:
        report = dict(
            step=step,
            target_nll=goal,
            first_hit=first_hit,
            best_step=best_step,
            best_nll=best_nll,
            best_gap=gap_closed(reference.mean().item(), teacher_dolma, best_nll),
            final_nll=row["dolma_nll"],
            final_gap=row["dolma_gap_closed_pct"],
        )
        (a.out / "summary.json").write_text(
            json.dumps(report, indent=2, allow_nan=False)
        )
        print("Link v0.6", report, flush=True)
    if a.white_geometry and rank == 0:
        if a.white_geometry in ("v05", "v05-balanced"):
            report = dict(
                first_active=adapter.first_active, active_steps=adapter.active_steps
            )
            print("Cov activation", report, flush=True)
            (a.out / "cov_activation.json").write_text(json.dumps(report))
        white_dd.compare(a.out)
    if wb:
        wb.finish()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
