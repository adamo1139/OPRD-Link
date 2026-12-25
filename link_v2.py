"""D7 component targets, local FFN replay and shared vocabulary geometry."""

import json
import random
import urllib.request
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from geometry import project, layer_loss
from features import blocks, feature


def local_output(mlp, inputs):
    # Replay only the observed response positions. Keep the ordinary
    # decoder path intact for hidden, attention and OPD.
    def run(x):
        y = mlp(x.unsqueeze(0))
        return (y[0] if isinstance(y, tuple) else y).squeeze(0)

    return checkpoint(
        run, inputs.detach(), use_reentrant=False, preserve_rng_state=False
    )


def components(model, states, aux, mb, link, args, device):
    targets = torch.cat([s["z"] for s in mb], dim=2).to(device)
    total = 0.0
    stats = {}
    for k, q in enumerate(link["signals"]):
        edge = link[q]
        sums = torch.zeros(3, device=device)
        weight = getattr(args, q + "_weight")
        for i, layer in enumerate(blocks(model)):
            j = model.offset + i
            x = (
                local_output(layer.mlp, aux[i]["input"])
                if q == "ffn"
                else feature(states, i, q, aux)
            )
            z = project(x, edge, j)
            loss, terms = layer_loss(
                z,
                targets[k],
                edge,
                j,
                link["channel"],
                args.edge_chunk,
                args.norm_weight,
            )
            total = total + weight * loss
            sums += terms
        for name, val in zip(
            ("global_distance", "channel_distance", "norm_error"), sums
        ):
            stats[q + "_" + name] = val
        stats[q + "_weighted"] = weight * (
            sums[0] + sums[1] + args.norm_weight * sums[2]
        )
    return total, stats


def table(model, name):
    if name == "embedding":
        return model.get_input_embeddings().weight
    if name == "head":
        return model.get_output_embeddings().weight
    raise ValueError("Invalid endpoint")


def relation(weight, ids, n):
    if (
        not 2 <= n <= len(ids)
        or min(ids) < 0
        or max(ids) >= weight.shape[0]
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Invalid vocabulary sample")
    rows = weight.index_select(0, torch.tensor(ids, device=weight.device)).float()
    u = F.normalize(rows, dim=1)
    return u @ u[:n].T


def relation_loss(weight, ids, n, target):
    err = relation(weight, ids, n) - target
    err.diagonal().zero_()
    return err.square().sum() / ((len(ids) - 1) * n)


def fetch(url, digest, name, ids, n, device):
    data = json.dumps(dict(digest=digest, name=name, ids=ids, n=n)).encode()
    with urllib.request.urlopen(url + "/relations", data=data, timeout=600) as response:
        buf = bytearray(response.read())
    if len(buf) != 4 * len(ids) * n:
        raise IOError("Wrong relation payload size")
    return torch.frombuffer(buf, dtype=torch.float32).view(len(ids), n).to(device)


def sample_ids(seqs, name, vocab, n, limit, seed):
    rng = random.Random(seed)
    anchors = rng.sample(vocab, n)
    if name == "embedding":
        active = {i for s in seqs for i in s["ids"]}
    else:
        active = {i for s in seqs for row in s["top16"] for i in row}
    other = sorted(active.difference(anchors))
    return anchors + rng.sample(other, min(limit, len(other)))


def endpoint(model, seqs, link, args, device):
    if model.offset == 0:
        name = "embedding"
    elif model.is_last:
        name = "head"
    else:
        return {}
    n = args.relation_anchors
    ids = sample_ids(
        seqs,
        name,
        link["vocab"],
        n,
        args.relation_active,
        args.seed + args.current_step,
    )
    target = fetch(args.teacher, link["digest"], name, ids, n, device)
    mse = relation_loss(table(model, name), ids, n, target)
    weighted = getattr(args, name + "_weight") * mse
    # Once per global batch. PP FP32 master hooks add this to the
    # subsequently token-normalized decoder gradients.
    weighted.backward()
    return {name + "_mse": mse.detach(), name + "_weighted": weighted.detach()}
