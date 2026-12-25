"""D9–D11: frozen relational alignment, gradient noise and cross-domain transfer."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
import random

import torch
import torch.nn.functional as F

from common import check_same_vocab, read_jsonl
from features import blocks
from geometry import identity
from opd_loss import surrogate
from probe_components import ROOT, load, device, save
from probe_link import examples, logits_at, kl
from common import render_prompt_ids
from probe_noise import sample_coordinates, gram_groups, noise, paired
from probe_component_grad import describe
from probe_weights import matrices
from relational import FLOW, Reference, trajectory, partition, segment_cost, target

SCALES = (1, 4, 16, 64, 0)


def tokens(r):
    return r["ids"][r["start"] :]


def select(rows, opt):
    rng = random.Random(opt.seed)
    fit = [r for r in rows if r["split"] == "fit"]
    val = [r for r in rows if r["split"] == "val"]
    rng.shuffle(fit)
    rng.shuffle(val)
    groups = [
        fit[: opt.center],
        fit[opt.center : opt.center + opt.bank],
        fit[opt.center + opt.bank : opt.center + opt.bank + opt.plan],
        val[: opt.responses],
    ]
    if list(map(len, groups)) != [opt.center, opt.bank, opt.plan, opt.responses]:
        raise ValueError("Insufficient calibration responses")
    seen = set()
    for group in groups:
        for r in group:
            key = str(r["id"]).rsplit(":", 1)[0]
            if key in seen or not 0 < r["start"] < len(r["ids"]):
                raise ValueError("Overlapping conversation or empty prompt/response")
            seen.add(key)
            r.pop("positions", None)
    return groups


@torch.no_grad()
def reference(model, center, bank, keys, indices, opt):
    ref = Reference(keys, opt.shrink)
    dev = device(model)
    for i, r in enumerate(center):
        if i % 32 == 0:
            print("Means", dev, i, flush=True)
        ref.update(trajectory(model, r, dev)[0], tokens(r))
    xs, ids = [], []
    for i, r in enumerate(bank):
        take = indices[i]
        if take:
            xs.append(trajectory(model, r, dev)[0][:, take])
            ids.extend(tokens(r)[j] for j in take)
    ref.finish(torch.cat(xs, 1), ids)
    return ref


def features(model, ref, r):
    x, h = trajectory(model, r, device(model))
    rel = ref.features(x, tokens(r), SCALES)
    with torch.no_grad():
        hidden = x[2::2]
        centered = hidden - hidden.mean(1, keepdim=True)
        rel["cka"] = F.normalize((centered @ centered.mT).flatten(1), dim=1)
    return rel, h


@torch.no_grad()
def plans(models, refs, rows):
    costs = {}
    for r in rows:
        a, b = [features(model, ref, r)[0] for model, ref in zip(models, refs)]
        for q, x in a.items():
            if q != "cka" and x.size(1):
                costs[q] = costs.get(q, 0) + segment_cost(
                    x, b[q].to(x.device), q in FLOW
                )
    edges = {q: partition(v) for q, v in costs.items()}
    m, n = map(lambda model: len(blocks(model)), models)
    edges["uniform"] = [round(i * n / m) for i in range(m + 1)]
    return edges


def geometry(a, b, edges, report, anchors):
    losses = {}
    for q, x in a.items():
        t = b[q].to(x.device)
        if q == "cka":
            if x.size(1) > 1:
                y = target(t, edges["raw"], False)
                report[q].append((x * y).sum(1).mean().cpu())
            continue
        if not x.size(1):
            losses[q] = x.sum()
            continue
        y = target(t, edges[q], q in FLOW)
        losses[q] = F.mse_loss(x, y)
        with torch.no_grad():
            uniform = target(t, edges["uniform"], q in FLOW)
            if q == "within":
                neg = y.roll(max(1, y.size(1) // 2), 1)
            else:
                neg = y.unflatten(1, (-1, anchors)).roll(anchors // 2, 2).flatten(1)
            report[q].append(
                torch.stack(
                    [
                        losses[q].detach(),
                        F.mse_loss(x, uniform),
                        F.mse_loss(x, neg),
                        F.cosine_similarity(x, y, dim=1).mean(),
                    ]
                ).cpu()
            )
    with torch.no_grad():
        x, y = a["raw"], target(b["raw"].to(a["raw"].device), edges["raw"], False)
        if x.size(1) > anchors:
            x, y = [z.unflatten(1, (-1, anchors)) for z in (x, y)]
            k = min(10, anchors)
            ix, iy = [z.topk(k).indices for z in (x, y)]
            overlap = (ix.unsqueeze(-1) == iy.unsqueeze(-2)).any(-1).float().mean()
            report["neighbors"].append(overlap.cpu())
    losses["multi"] = torch.stack(
        [losses["conditional"]] + [losses[f"pool{i}"] for i in SCALES[1:]]
    ).mean()
    return losses


def logits(model, h, r, vocab):
    return (
        logits_at(model, h, range(r["start"], len(r["ids"])))
        .index_select(1, vocab)
        .log_softmax(-1)
    )


def evaluate(models, refs, r, edges, vocabs, report, source):
    s, t = models
    with torch.no_grad():
        b, th = features(t, refs[1], r)
        p = logits(t, th, r, vocabs[1]).to(device(s))
    a, sh = features(s, refs[0], r)
    with torch.set_grad_enabled(source):
        losses = geometry(a, b, edges, report, refs[0].anchors[0].size(-1))
    del a, b
    q = logits(s, sh, r, vocabs[0])
    labels = torch.tensor(tokens(r), device=q.device)
    ids = torch.searchsorted(vocabs[0], labels)
    if not torch.equal(vocabs[0][ids], labels):
        raise ValueError("Token outside shared vocabulary")
    lp = q.gather(1, ids[:, None]).flatten()
    if not source:
        return {"forward_kl": kl(p, q).sum(), "nll": -lp.sum()}
    n = len(ids)
    losses = {k: v * n for k, v in losses.items()}
    losses["power"] = surrogate(
        lp, lp.detach(), p.gather(1, ids[:, None]).flatten(), "power", 10
    )
    top, idx = q.topk(16)
    losses["top16"] = kl(top.log_softmax(-1), p.gather(1, idx).log_softmax(-1)).sum()
    return losses


def sketch(losses, params, coords):
    result = {
        k: torch.zeros(len(losses), len(idx), device=idx.device)
        for k, idx in coords.items()
    }
    for j, obj in enumerate(losses.values()):
        grads = torch.autograd.grad(
            obj,
            tuple(params.values()),
            allow_unused=True,
            retain_graph=j + 1 < len(losses),
        )
        for k, g in zip(params, grads):
            if g is not None:
                idx = coords[k]
                result[k][j] = (
                    g.flatten().index_select(0, idx).float()
                    * (g.numel() / len(idx)) ** 0.5
                )
        del grads, g
    return {k: x.cpu() for k, x in result.items()}


def analyze(samples, lengths, labels, domains, dev, seed):
    n = len(samples)
    m = len(labels)
    rng = torch.Generator().manual_seed(seed)
    perms = torch.stack([torch.randperm(n, generator=rng) for _ in range(16)])
    lens = torch.tensor(lengths, dtype=torch.double)
    output = {}
    for (layer, part), g in gram_groups(samples, dev).items():
        if not g.isfinite().all():
            raise ValueError("Nonfinite gradient sketch")
        full = g.reshape(n, m, n, m)
        pooled = describe(full.sum((0, 2)) / lens.sum().square())
        rows = {}
        for i, q in enumerate(labels):
            mat = full[:, i, :, i]
            rows[q] = dict(
                norm=pooled["norm"][i],
                cos_power=pooled["cos"][i][labels.index("power")],
                **noise(mat, lens),
                stability={
                    b: paired(mat, perms, b)
                    for b in (1, 4, 8, 16, 32, 64)
                    if b * 2 <= n
                },
            )
        output[f"{layer:02d}/{part}"] = dict(metrics=rows, pooled=pooled, transfer={})
    # Compare sums of the very same sampled coordinates across disjoint domains.
    pooled = {
        k: torch.cat(
            [
                sum(r[k] for r in subset)
                for subset in (samples, samples[::2], samples[1::2])
            ]
        )
        for k in samples[0]
    }
    for domain, ref in domains.items():
        joint = {k: torch.cat([x, ref[k]]) for k, x in pooled.items()}
        for (layer, part), g in gram_groups([joint], dev).items():
            cos = describe(g)["cos"]
            section = output[f"{layer:02d}/{part}"]
            for offset, field in enumerate(("transfer", "source_even", "source_odd")):
                section.setdefault(field, {})[domain] = {
                    q: dict(zip(("forward_kl", "nll"), cos[i + offset * m][-2:]))
                    for i, q in enumerate(labels)
                }
    return output


def report(out, metrics, results, domains):
    lines = [
        "# D9 · Held-out relational alignment",
        "",
        "| Set | Term | N | Fit MSE | Uniform MSE | Shifted MSE | Cos |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    def fmt(x):
        return "—" if x is None else f"{x:.5g}"

    for name, terms in metrics.items():
        for q, v in terms.items():
            if q in ("neighbors", "cka"):
                continue
            lines.append(
                f"| {name} | {q} | {len(v)} | "
                + " | ".join(map(fmt, torch.stack(v).mean(0).tolist()))
                + " |"
            )
    lines.extend(["", "Anchor neighbor overlap and linear CKA", ""])
    for name, terms in metrics.items():
        if terms.get("neighbors"):
            lines.append(
                f"- {name} overlap {torch.stack(terms['neighbors']).mean():.5f}, CKA {torch.stack(terms['cka']).mean():.5f}"
            )
    for group, data in results.items():
        sizes = next(iter(data["metrics"].values()))["stability"]
        columns = (
            ["Term", "Norm", "GNS", "Power cos"]
            + [f"B{b}" for b in sizes]
            + [f"{d} {k}" for d in domains for k in ("KL", "NLL")]
        )
        lines.extend(
            [
                "",
                f"## D10–D11 · {group}",
                "",
                "| " + " | ".join(columns) + " |",
                "|---|" + "---:|" * (len(columns) - 1),
            ]
        )
        for q, row in data["metrics"].items():
            vals = [row["norm"], row["gns"], row["cos_power"]] + [
                v["mean"] if v else None for v in row["stability"].values()
            ]
            for domain in domains:
                vals.extend(data["transfer"][domain][q].values())
            lines.append("| " + q + " | " + " | ".join(map(fmt, vals)) + " |")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("Done", out / "results.md", flush=True)


def run(models, groups, ood, vocab, opt):
    center, bank, fit, rows = groups
    counts = Counter(i for r in center for i in tokens(r))
    keys = [i for i, _ in counts.most_common(opt.keys)]
    positions = [(i, j) for i, r in enumerate(bank) for j in range(len(tokens(r)))]
    indices = [[] for _ in bank]
    for i, j in random.Random(opt.seed + 1).sample(positions, opt.anchors):
        indices[i].append(j)
    refs = [reference(model, center, bank, keys, indices, opt) for model in models]
    edges = plans(models, refs, fit)
    save(opt.out / "plans.json", edges)
    save(opt.out / "references.json", dict(keys=keys, indices=indices))
    print("Depth partitions", edges, flush=True)
    vocabs = [vocab.to(device(m)) for m in models]
    metrics = defaultdict(lambda: defaultdict(list))
    samples = []
    domains = {}
    with ExitStack() as stack:
        params = {
            (i - 1, k): p
            for i in opt.blocks
            for k, p in stack.enter_context(matrices(blocks(models[0])[i - 1])).items()
        }
        coords = sample_coordinates(params, opt.coordinates, opt.seed + 2)
        for j, r in enumerate(rows):
            losses = evaluate(models, refs, r, edges, vocabs, metrics["cal_val"], True)
            labels = list(losses)
            samples.append(sketch(losses, params, coords))
            del losses
            if j % 8 == 0:
                print("Validation", j + 1, len(rows), flush=True)
        for name, _, r in ood:
            if name == "cal_val":
                raise ValueError("Reserved domain")
            losses = evaluate(models, refs, r, edges, vocabs, metrics[name], False)
            grad = sketch(losses, params, coords)
            if name not in domains:
                domains[name] = grad
            else:
                for k, v in grad.items():
                    domains[name][k] += v
            del losses
    if getattr(opt, "compare", None):
        alternate = load(opt.compare, opt.compare_device)
        with torch.no_grad():
            altref = reference(alternate, center, bank, keys, indices, opt)
            for name, r in [("cal_val", r) for r in rows] + [(n, r) for n, _, r in ood]:
                b, _ = features(models[1], refs[1], r)
                a, _ = features(alternate, altref, r)
                geometry(a, b, edges, metrics["compare/" + name], opt.anchors)
    save(
        opt.out / "alignment.json",
        {
            d: {q: torch.stack(v).tolist() for q, v in terms.items()}
            for d, terms in metrics.items()
        },
    )
    results = analyze(
        samples,
        [len(tokens(r)) for r in rows],
        labels,
        domains,
        device(models[0]),
        opt.seed + 3,
    )
    save(opt.out / "gradients.json", dict(labels=labels, groups=results))
    report(opt.out, metrics, results, domains)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, default=ROOT / "adapter")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks", type=Path)
    parser.add_argument(
        "--compare", type=Path, help="Optional additional student for D9"
    )
    parser.add_argument("--compare-device", default="cuda:3")
    parser.add_argument(
        "--devices",
        nargs=2,
        default=["cuda:1", "cuda:2"],
        metavar=("TEACHER", "STUDENT"),
    )
    parser.add_argument("--blocks", type=int, nargs="+", default=[1, 8, 16])
    for key, value in dict(
        center=256,
        bank=32,
        plan=32,
        responses=64,
        coordinates=8192,
        anchors=128,
        keys=1024,
        seed=91,
    ).items():
        parser.add_argument("--" + key, type=int, default=value)
    parser.add_argument("--shrink", type=float, default=8.0)
    opt = parser.parse_args()
    if (
        min(
            opt.center,
            opt.bank,
            opt.plan,
            opt.responses - 1,
            opt.coordinates,
            opt.anchors - 1,
            opt.keys,
            opt.shrink,
        )
        <= 0
    ):
        parser.error("Invalid sizes")
    info = json.loads((opt.adapter / "manifest.json").read_text())
    paths = [info["args"][k] for k in ("student", "teacher")]
    for role, path in zip(("student", "teacher"), paths):
        if identity(path) != info["identity"][role]:
            raise ValueError(f"{role} does not match cached responses")
    from transformers import AutoTokenizer

    ts = [AutoTokenizer.from_pretrained(p, trust_remote_code=True) for p in paths]
    check_same_vocab(*ts)
    if opt.compare:
        check_same_vocab(
            ts[0], AutoTokenizer.from_pretrained(opt.compare, trust_remote_code=True)
        )
    groups = select(read_jsonl(opt.adapter / "sequences.jsonl"), opt)
    ood = list(examples(ts[0], opt.adapter, 0, opt.tasks))
    if not opt.tasks:
        for i, (prompt, answer) in enumerate(
            [
                (
                    "Ala jest wyższa od Oli. Ola jest wyższa od Ewy. Kto jest najniższy?",
                    "Ewa, bo jest niższa od Oli, a Ola jest niższa od Ali.",
                ),
                (
                    "Wyprzedzam osobę na drugim miejscu. Które miejsce teraz zajmuję?",
                    "Drugie. Zajmuję miejsce wyprzedzonej osoby.",
                ),
                (
                    "Jeśli pada, chodnik jest mokry. Chodnik jest mokry. Czy na pewno pada?",
                    "Nie. Chodnik mógł zostać polany wodą.",
                ),
                (
                    "Wszystkie zorby są niebieskie. Żadne niebieskie zwierzę nie lata. Czy zorb będący zwierzęciem lata?",
                    "Nie. Jest niebieskim zwierzęciem, więc nie lata.",
                ),
                (
                    "Ola schowała klucz do torby. Pod jej nieobecność Jan przełożył go do szuflady. Gdzie Ola najpierw będzie szukać klucza?",
                    "W torbie, bo nie widziała, jak Jan przełożył klucz.",
                ),
                (
                    "Wczoraj była środa. Jaki dzień będzie pojutrze?",
                    "Sobota. Dziś jest czwartek, a jutro piątek.",
                ),
            ]
        ):
            ids = render_prompt_ids(ts[0], [dict(role="user", content=prompt)], False)
            ood.append(
                (
                    "logic",
                    i,
                    dict(
                        start=len(ids),
                        ids=ids + ts[0].encode(answer, add_special_tokens=False),
                    ),
                )
            )
    opt.out.mkdir(parents=True, exist_ok=False)
    save(
        opt.out / "settings.json",
        dict(
            options=vars(opt),
            identity=info["identity"],
            splits={
                k: [r["id"] for r in group]
                for k, group in zip(("means", "anchors", "plan", "val"), groups)
            },
            tasks=ood,
        ),
    )
    torch.manual_seed(opt.seed)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    models = [load(p, d) for p, d in zip(paths, reversed(opt.devices))]
    if (
        len(set(opt.blocks)) != len(opt.blocks)
        or min(opt.blocks) < 1
        or max(opt.blocks) > len(blocks(models[0]))
    ):
        parser.error("Invalid blocks")
    run(models, groups, ood, torch.tensor(sorted(set(ts[0].get_vocab().values()))), opt)


if __name__ == "__main__":
    main()
