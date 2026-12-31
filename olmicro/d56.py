"""Independent output coupling and fixed-context anchor refresh controls."""

import torch
import torch.distributed as dist
import link45
import link06

CROSS_WEIGHT = 0.1
REFRESH = 50


def cross_loss(s, t, sw, tw, indices):
    """Sum per-position squared logit errors relative to teacher logit energy."""
    ids = torch.as_tensor(indices, device=s.device)

    def logits(x, w):
        z = x.float() @ w.index_select(0, ids).float().T
        return z - z.mean(-1, keepdim=True)

    with torch.no_grad():
        target = logits(t, tw)
    pred = logits(s, sw)
    return (
        (pred - target).square().mean(-1) / target.square().mean(-1).clamp_min(1e-6)
    ).sum()


@torch.no_grad()
def replay(student, windows, a):
    # Reconstruct the first draw of link06.calibrate. Earlier pilots saved
    # the bank but omitted the source token IDs and position indices.
    device = next(student.parameters()).device
    batches = []
    student.eval()
    with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
        if device.type == "cuda":
            torch.cuda.manual_seed(a.seed + 6000)
        else:
            torch.random.default_generator.manual_seed(a.seed + 6000)
        for batch in windows[:128].split(16):
            ids, mask = link45.rollout(
                student, batch[:, : a.prefix].to(device, torch.long), a.response
            )
            batches.append(link45.records(ids, mask, True))
    n = sum(len(row["positions"]) for batch in batches for row in batch)
    if n < 1024:
        raise ValueError("Insufficient replay positions")
    idx = torch.randperm(n, generator=torch.Generator().manual_seed(a.seed))[:1024]
    return batches, idx


@torch.no_grad()
def final_bank(student, contexts):
    device = next(student.parameters()).device
    batches, idx = contexts
    student.eval()
    chunks = []
    for rows in batches:
        _, _, last, _ = link45.capture(student, rows, device)
        chunks.extend(last[k, row["positions"]] for k, row in enumerate(rows))
    x = torch.cat(chunks).index_select(0, idx.to(device)).float()
    return link06.bank([x], {})[0]


@torch.no_grad()
def init_refresh(adapter, teacher, windows, a, rank):
    adapter.left["original_final"] = adapter.left["bank"][-1]
    if rank == 0:
        ctx = replay(adapter.student, windows, a)
        for model, side in ((adapter.student, adapter.left), (teacher, adapter.right)):
            torch.testing.assert_close(
                final_bank(model, ctx),
                side["bank"][-1],
                atol=1e-6,
                rtol=1e-5,
                msg="D56-C replay does not reproduce D55-C anchors. Refusing to mix contexts.",
            )
        torch.save(ctx, a.out / "contexts.pt")
        print("Verified 1024 paired D55-C anchor positions", flush=True)
        return ctx
    return None


@torch.no_grad()
def refresh(adapter, ctx, rank):
    bank = (
        final_bank(adapter.student, ctx)
        if rank == 0
        else adapter.left["original_final"]
    )
    new = tuple(v.contiguous().clone() for v in bank)
    for tensor in new:
        dist.broadcast(tensor, src=0)
    adapter.left["bank"][-1] = new
    return (new[1] * adapter.left["original_final"][1]).sum(-1).mean().item()
