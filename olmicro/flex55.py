"""D55-C. Rank teacher PCA directions by sensitivity to next-token NLL."""

import json
from pathlib import Path
import torch
import torch.distributed as dist
import torch.nn.functional as F

import pca53


def scores(teacher, windows, basis, prefix, response):
    # With a frozen teacher the embedding leaf keeps the block outputs differentiable.
    layers = teacher.model.layers
    if len(layers) != len(basis):
        raise ValueError("PCA depth mismatch")
    total = basis.new_zeros(len(layers), basis.shape[-1])
    states = []

    def record(module, inputs, output):
        states.append(output[0] if isinstance(output, tuple) else output)

    handles = [layer.register_forward_hook(record) for layer in layers]
    try:
        for batch in windows.split(2):
            states.clear()
            tokens = batch[:, : prefix + response].to(basis.device, torch.long)
            x = teacher.get_input_embeddings()(tokens[:, :-1]).detach().requires_grad_()
            last = teacher.model(inputs_embeds=x, use_cache=False).last_hidden_state
            logits = teacher.lm_head(last[:, prefix - 1 :])
            loss = F.cross_entropy(
                logits.flatten(0, 1).float(),
                tokens[:, prefix:].flatten(),
                reduction="sum",
            )
            grads = torch.autograd.grad(loss, states)
            for i, (g, p) in enumerate(zip(grads, basis, strict=True)):
                # Project the gradient before taking its absolute value.
                total[i] += (g[:, prefix - 1 :].float() @ p).abs().sum((0, 1))
    finally:
        for h in handles:
            h.remove()
    return total


def select(full, importance, dim):
    if not torch.isfinite(importance).all() or (importance.max(1).values <= 0).any():
        raise ValueError("Invalid teacher gradient scores")
    # Keep D53 PCA order so an unchanged subset reproduces D54-C groupings.
    idx = (
        importance.argsort(dim=1, descending=True, stable=True)[:, :dim].sort(1).values
    )
    return full.gather(2, idx[:, None, :].expand(-1, full.size(1), -1)), idx


def configure(adapter, teacher, windows, a, rank, world):
    full = pca53.wide(adapter, teacher, windows, a, rank, world)
    if a.ranking_source:
        src = Path(a.ranking_source)
        cache = a.root / f"d53-hidden-{a.adapter_sha256}-{a.seed}-{a.calibration}.pt"
        if pca53.digest(cache) != (src / "pca.sha256").read_text().strip():
            raise ValueError("D55-C PCA cache changed")
        report = json.loads((src / "ranking.json").read_text())
        importance = torch.tensor(
            report["mean_abs_gradient"], device=full.device, dtype=full.dtype
        )
        basis, idx = select(full, importance, 256)
        if idx.tolist() != report["selected"]:
            raise ValueError("D55-C ranking mismatch")
        adapter.right["hidden"]["basis"] = basis
        if rank == 0:
            (a.out / "ranking.json").write_text(json.dumps(report, allow_nan=False))
            print("Reused D55-C gradient ranking", src, flush=True)
        return
    teacher.eval()
    importance = scores(teacher, windows[:128][rank::world], full, a.prefix, a.response)
    dist.all_reduce(importance)
    importance /= 128 * a.response
    basis, idx = select(full, importance, 256)
    adapter.right["hidden"]["basis"] = basis
    if rank == 0:
        overlap = (idx < 256).sum(1).tolist()
        report = dict(
            selected=idx.tolist(),
            mean_abs_gradient=importance.tolist(),
            **(
                {"overlap_with_d60": overlap}
                if getattr(a, "d62_source", None)
                else {"overlap_with_d54_c": overlap}
            ),
            windows=128,
            targets=128 * a.response,
        )
        (a.out / "ranking.json").write_text(json.dumps(report, allow_nan=False))
        print(
            "D62 shared directions with D60 per block (out of 256)"
            if getattr(a, "d62_source", None)
            else "D55-C shared directions with D54-C per block (out of 256)",
            overlap,
            flush=True,
        )
