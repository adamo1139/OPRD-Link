"""Frozen Run15. Compare full decoder matrix gradients across two disjoint batches."""

import torch
import torch.nn.functional as F
from features import blocks, capture, feature
from geometry import project, layer_loss
from probe_components import CHANNELS, device, mapped, projected, emit, endpoint_tables
from probe_link import kl, logits_at
from probe_weights import matrices

OBJECTIVES = (*CHANNELS, "top16", "local_attention", "local_ffn")


def group(key):
    if "fused_experts" in key:
        return "routed"
    if "shared_experts" in key:
        return "shared"
    return "mlp" if key.startswith("mlp.") else "attention"


def objectives(
    base, sl, row, target, teacher_logits, vocab, start, *, local_layers=None
):
    h, aux, last, _ = capture(base, [row], device(base), extras=True)
    losses = {}
    local = {}
    for q in CHANNELS:
        edge = sl[q]
        terms = []
        for i in range(start, len(aux)):
            z = project(feature(h, i, q, aux), edge, i)
            loss, _ = layer_loss(z, target[q], edge, i, sl["channel"], 4, 0.1)
            terms.append(loss)
        losses[q] = sum(terms)
        if q in CHANNELS[2:]:
            losses["local_" + q] = terms[0]
            for i in local_layers or ():
                local[i, "local_" + q] = terms[i - start]
    pos = range(row["start"], len(row["ids"]))
    logits = logits_at(base, last, pos).index_select(1, vocab)
    top, idx = logits.topk(16)
    losses["top16"] = kl(
        top.log_softmax(-1), teacher_logits.gather(1, idx).log_softmax(-1)
    ).sum()
    return losses if local_layers is None else (losses, local)


def accumulate(params, losses, acc, work):
    for j, q in enumerate(OBJECTIVES):
        # Restrict the local VJP to the module writing this update. No earlier
        # operation uses those parameters in these untied decoder blocks.
        keys = [
            k
            for k in params
            if not q.startswith("local_")
            or (group(k) == "attention") == (q == "local_attention")
        ]
        grads = torch.autograd.grad(
            losses[q],
            [params[k] for k in keys],
            allow_unused=True,
            retain_graph=j + 1 < len(OBJECTIVES),
        )
        for k, g in zip(keys, grads):
            if g is None:
                continue
            if (k, q) not in acc:
                acc[k, q] = torch.zeros(g.numel(), device=work, dtype=torch.float32)
            acc[k, q].add_(g.flatten().to(work))
        del grads


def grams(params, batches, work):
    totals = {}
    for k, p in params.items():
        vectors = [b.get((k, q)) for b in batches for q in OBJECTIVES]
        total = torch.zeros(
            len(vectors), len(vectors), device=work, dtype=torch.float64
        )
        for offset in range(0, p.numel(), 524288):
            size = min(524288, p.numel() - offset)
            zero = torch.zeros(size, device=work)
            x = torch.stack(
                [zero if v is None else v[offset : offset + size] for v in vectors]
            )
            total += x @ x.T
        for label in (group(k), "block"):
            totals[label] = totals.get(label, 0) + total
    return totals


def describe(g):
    norms = g.diag().clamp_min(0).sqrt()
    den = norms.outer(norms)
    cos = (g / den).clamp(-1, 1)
    return dict(
        norm=norms.tolist(),
        cos=[
            [x if d else None for x, d in zip(row, dr)]
            for row, dr in zip(cos.tolist(), den.tolist())
        ],
    )


def summarize(g, counts):
    n = len(OBJECTIVES)
    joint = g.cpu().reshape(2, n, 2, n)
    info = describe(g.cpu())
    return dict(
        labels=OBJECTIVES,
        tokens=counts,
        combined=describe(joint.sum((0, 2)) / sum(counts) ** 2),
        batches=[describe(joint[i, :, i, :] / c**2) for i, c in enumerate(counts)],
        stability=[info["cos"][i][n + i] for i in range(n)],
    )


def endpoint_grad(base, teacher, examples, vocab, anchors):
    """Compare direct Top16 and token-geometry gradients on the union of active rows."""
    dev = device(base)
    rows = {"embedding": [], "lm_head": []}
    count = 0
    for row, _, p in examples:
        pos = range(row["start"], len(row["ids"]))
        count += len(pos)
        ids = torch.tensor([row["ids"]], device=dev)
        x = base.get_input_embeddings()(ids).detach().requires_grad_()
        last = capture(base, [row], dev, inputs=x, retain_states=False)[2]
        top, idx = logits_at(base, last, pos).index_select(1, vocab).topk(16)
        obj = kl(top.log_softmax(-1), p.gather(1, idx).log_softmax(-1)).sum()
        dx, dt = torch.autograd.grad(obj, (x, top))
        rows["embedding"].append((ids.flatten(), dx[0].float()))
        predictors = last.detach()[0, row["start"] - 1 : -1].float()
        rows["lm_head"].append(
            (
                vocab[idx].flatten(),
                (dt[:, :, None] * predictors[:, None, :]).flatten(0, 1),
            )
        )
    result = {}
    for name, pairs in rows.items():
        ids, inverse = torch.cat([k for k, _ in pairs] + [anchors.to(dev)]).unique(
            return_inverse=True
        )
        s = endpoint_tables(base)[name].weight[ids].detach().float().requires_grad_()
        t = (
            endpoint_tables(teacher)[name]
            .weight[ids.to(device(teacher))]
            .to(dev)
            .detach()
            .float()
        )
        opd = (
            torch.zeros_like(s).index_add_(
                0, inverse[: -len(anchors)], torch.cat([v for _, v in pairs])
            )
            / count
        )

        def similarities(x):
            u = F.normalize(x, dim=1)
            return u @ u[inverse[-len(anchors) :]].T

        err = similarities(s) - similarities(t)
        obj = err.square().sum() / ((len(ids) - 1) * len(anchors))
        rel = torch.autograd.grad(obj, s)[0]
        v = torch.stack([opd.flatten(), rel.flatten()])
        result[name] = dict(
            rows=len(ids),
            mse=float(obj.detach()),
            labels=["top16", "relation"],
            **describe(v @ v.T),
        )
    return result


def gradients(base, teacher, data, rows, indices, vocab, anchors, out, report, work):
    dev = device(base)
    sl = mapped(data, "student", dev)
    tl = mapped(data, "teacher", device(teacher))
    vocab = vocab.to(dev)
    examples = []
    with torch.no_grad():
        for r in rows:
            row = dict(ids=r["ids"], start=r["start"])
            y, last = projected(teacher, tl, row)
            pos = range(row["start"], len(row["ids"]))
            p = logits_at(teacher, last, pos).to(dev).index_select(1, vocab)
            examples.append((row, {q: v.to(dev) for q, v in y.items()}, p))
    report("C endpoints", endpoint_grad(base, teacher, examples, vocab, anchors))
    parts = [examples[::2], examples[1::2]]
    counts = [sum(len(r["ids"]) - r["start"] for r, _, _ in part) for part in parts]
    for index in indices:
        if not 1 <= index <= len(blocks(base)):
            raise ValueError("Block numbers start at 1 and must exist")
        with matrices(blocks(base)[index - 1]) as params:
            batches = [{}, {}]
            for part, acc in zip(parts, batches):
                for example in part:
                    losses = objectives(base, sl, *example, vocab, index - 1)
                    accumulate(params, losses, acc, work)
                    del losses
            totals = grams(params, batches, work)
            del batches, acc
        for label, g in totals.items():
            obj = summarize(g, counts)
            emit(out / "C.jsonl", dict(block=index, group=label, **obj))
            report(
                f"C {index} {label}",
                dict(
                    labels=OBJECTIVES,
                    norm=obj["combined"]["norm"],
                    cos_top16=obj["combined"]["cos"][4],
                    stability=obj["stability"],
                ),
            )
