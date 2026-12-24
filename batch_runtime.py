"""Per-rank targets and matched FSDP calls with global response-token normalization."""

import torch
import time
import torch.distributed as dist
from features import microbatches, capture, feature
from geometry import SIGNALS, project, layer_loss
from training_utils import fsdp_token_mean
from teacher_server import request


def link_loss(model, mb, link, device, args):
    states, _, _, _ = capture(model, mb, device)
    return geometry_loss(states, mb, link, args, device)


def geometry_loss(states, mb, link, args, device, offset=0):
    targets = torch.cat([s["z"] for s in mb], dim=2).to(device)
    total = 0.0
    stats = {}
    for k, q in enumerate(SIGNALS):
        edge = link[q]
        sums = torch.zeros(3, device=device)
        weight = (1 - args.delta_weight, args.delta_weight)[k]
        for i in range(len(states) - 1):
            z = project(feature(states, i, q), edge, i + offset)
            loss, terms = layer_loss(
                z, targets[k], edge, i + offset, link["channel"], args.edge_chunk, args.norm_weight
            )
            sums += terms
            total = total + weight * loss
        for name, val in zip(("global_distance", "channel_distance", "norm_error"), sums):
            stats[q + "_" + name] = val
    return total, stats


def run_batch(model, seqs, link, args, device, progress, control):
    world, rank = dist.get_world_size(), dist.get_rank()
    ordered = sorted(enumerate(seqs), key=lambda pair: -len(pair[1]["ids"]))
    local = ordered[rank::world]
    rows = [s for _, s in local]
    # Only small metadata crosses the trainer control group.
    start = time.monotonic()
    request(args.teacher, rows, link["digest"])
    logs = [None] * world
    dist.all_gather_object(logs, [(i, s["t_logp"]) for i, s in local], group=control)
    for part in logs:
        for i, lp in part:
            seqs[i]["t_logp"] = lp
    teacher_seconds = time.monotonic() - start
    mbs = microbatches(rows, args.micro_tokens, args.micro_sequences)
    n = torch.tensor(len(mbs), device=device)
    dist.all_reduce(n, op=dist.ReduceOp.MAX)
    count = int(n)
    tokens = sum(len(s["ids"]) - s["start"] for s in seqs)
    sums = torch.zeros(7, device=device)
    model.train()
    for i in range(count):
        real = i < len(mbs)
        mb = mbs[i] if real else [mbs[0][0]]
        loss, stats = link_loss(model, mb, link, device, args)
        sums += torch.stack([loss.detach(), *stats.values()]) * float(real)
        fsdp_token_mean(loss * float(real), tokens, world).backward()
        progress(i + 1, count)
    for s in rows:
        del s["z"]
    dist.all_reduce(sums)
    if not sums.isfinite().all():
        raise FloatingPointError("Non-finite Link loss")
    return dict(
        zip(["loss", *stats], (sums / tokens).tolist()),
        microbatches_per_rank=count,
        teacher_seconds=teacher_seconds,
    )
