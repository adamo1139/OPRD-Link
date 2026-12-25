"""Read-only Run15 / Link-370 probes. No rollout, optimizer or parameter gradients."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import random
from statistics import mean
from types import SimpleNamespace
import torch
import torch.nn.functional as F

from common import load_model, check_same_vocab, render_prompt_ids
from features import blocks, capture, feature, targets_for
from geometry import SIGNALS, load_link, project, edge_terms
from batch_runtime import geometry_loss
from moe_fast import patch_model, moe_blocks
from publish_top16 import RUN
import probe_temperature

# Fixed reference continuations, deliberately short. These are probes, not a benchmark.
TASKS = {
    "math": [
        (
            "Oblicz 17 razy 24, rozpisując mnożenie.",
            "17 × 24 = 17 × 20 + 17 × 4 = 340 + 68 = 408.",
        ),
        (
            "Rozwiąż 3x + 7 = 28.",
            "Odejmujemy 7 od obu stron i otrzymujemy 3x = 21, więc x = 7.",
        ),
        (
            "Ile wynosi pole koła o średnicy 12 cm?",
            "Promień wynosi 6 cm, zatem pole wynosi π × 6² = 36π cm².",
        ),
        (
            "Cena spadła ze 120 zł do 90 zł. O ile procent?",
            "Cena spadła o 30 zł. Dzielimy 30 przez 120 i otrzymujemy 25%.",
        ),
        (
            "Ile jest liczb parzystych od 11 do 31 włącznie?",
            "Są to liczby od 12 do 30 z krokiem 2, czyli (30 − 12) / 2 + 1 = 10 liczb.",
        ),
        (
            "Jaka jest szansa dwóch orłów w dwóch rzutach uczciwą monetą?",
            "Rzuty są niezależne, więc prawdopodobieństwo wynosi 1/2 × 1/2 = 1/4.",
        ),
    ],
    "code": [
        (
            "Napisz w Pythonie funkcję sprawdzającą palindrom.",
            "```python\ndef palindrom(s):\n    return s == s[::-1]\n```",
        ),
        (
            "W SQL wybierz miasta z tabeli adresy występujące więcej niż raz.",
            "```sql\nSELECT miasto FROM adresy GROUP BY miasto HAVING COUNT(*) > 1;\n```",
        ),
        (
            "Co wypisze Python po wykonaniu print(list(range(2, 10, 3)))?",
            "Wypisze `[2, 5, 8]`, ponieważ górna granica jest wyłączna.",
        ),
        (
            "Podaj funkcję JS zwracającą liczby dodatnie z tablicy.",
            "```js\nfunction dodatnie(arr) {\n  return arr.filter(x => x > 0);\n}\n```",
        ),
        (
            "Jak w Pythonie usunąć duplikaty z listy xs zachowując kolejność?",
            "Użyj `list(dict.fromkeys(xs))`. Słownik zachowa kolejność pierwszych wystąpień.",
        ),
        (
            "Napisz w Pythonie funkcję liczącą sumę kwadratów elementów listy.",
            "```python\ndef suma_kwadratow(xs):\n    return sum(x*x for x in xs)\n```",
        ),
    ],
    "chat": [
        (
            "Przeproś krótko za spóźnienie na spotkanie.",
            "Przepraszam za spóźnienie. Dziękuję za cierpliwość i za to, że na mnie poczekaliście.",
        ),
        (
            "Jak zaprosić sąsiadów na kawę w sobotę?",
            "Cześć! Może wpadniecie do nas w sobotę na kawę i ciasto?",
        ),
        (
            "Jak przygotować się do pierwszego dnia w nowej pracy?",
            "Sprawdź wcześniej trasę do biura, przygotuj dokumenty i zapisz pytania do zespołu.",
        ),
        (
            "Napisz dwa zdania o jesieni w górach.",
            "Na stokach złocą się buki. Nad doliną unosi się poranna mgła.",
        ),
        (
            "Napisz uprzejmą odmowę udziału w konferencji.",
            "Dziękuję za zaproszenie. Niestety w tym terminie mam już inne zobowiązania.",
        ),
        (
            "Doradź mi prosty obiad z jajek i ziemniaków.",
            "Ugotuj ziemniaki i podaj je z jajkiem sadzonym oraz mizerią.",
        ),
    ],
}


def examples(tok, folder, count, custom):
    if count:
        rows = [
            json.loads(line)
            for line in (folder / "sequences.jsonl").read_text().splitlines()
        ]
        pool = [s for s in rows if s["split"] == "val"]
        for i, s in enumerate(random.Random(370).sample(pool, count)):
            yield "cal_val", i, s
    tasks = json.loads(custom.read_text()) if custom else TASKS
    for group, pairs in tasks.items():
        for i, (prompt, answer) in enumerate(pairs):
            ids = render_prompt_ids(tok, [dict(role="user", content=prompt)], False)
            yield (
                group,
                i,
                dict(
                    start=len(ids),
                    ids=ids + tok.encode(answer, add_special_tokens=False),
                ),
            )


def kl(q, p):
    return (q.exp() * (q - p)).sum(-1)


def distribution(logits, teacher, labels, base_ids):
    q, p = logits.log_softmax(-1), teacher.log_softmax(-1)
    ids = q.topk(16).indices

    def restricted(idx):
        return kl(q.gather(1, idx).log_softmax(-1), p.gather(1, idx).log_softmax(-1))

    return dict(
        kl=kl(q, p),
        forward_kl=kl(p, q),
        top16=restricted(ids),
        fixed16=restricted(base_ids),
        teacher_mass=p.gather(1, ids).exp().sum(-1),
        top1=(q.argmax(-1) == p.argmax(-1)).float(),
        nll=-q.gather(1, labels[:, None]).flatten(),
        teacher_nll=-p.gather(1, labels[:, None]).flatten(),
        entropy=-(q.exp() * q).sum(-1),
    )


def logits_at(model, last, pos):
    return model.get_output_embeddings()(
        last[0, torch.tensor(pos, device=last.device) - 1]
    ).float()


def transport(x, y, weights, perm, channel, norm_weight, conflict):
    p = weights / weights.sum()
    target = (p[:, None, None] * F.normalize(y, dim=-1)).sum(0)
    bound = target.norm(dim=-1).mean()
    cos = (target * F.normalize(x, dim=-1)).sum(-1).mean()
    out = dict(
        ceiling=bound,
        cos=cos,
        room=bound - cos,
        uncorrelated=p.norm(),
        shifted_cos=(target.roll(1, 0) * F.normalize(x, dim=-1)).sum(-1).mean(),
    )
    if len(x) > 1:
        # Exact expected mismatched cosine over all distinct positions in this response.
        u = F.normalize(x, dim=-1)
        mismatch = ((target.sum(0) * u.sum(0)).sum() / len(x) - cos) / (len(x) - 1)
        out.update(mismatch=mismatch, specific=cos - mismatch)
    if conflict:
        with torch.enable_grad():
            leaf = x.detach().expand_as(y).clone().requires_grad_()
            terms = edge_terms(leaf, y, perm, channel)
            g = torch.autograd.grad(
                terms @ x.new_tensor([1, 1, norm_weight]), leaf, torch.ones_like(p)
            )[0].flatten(1)
        u = F.normalize(g, dim=1)
        pair = p[:, None] * p[None, :]
        pair.fill_diagonal_(0)
        out.update(
            coherence=(p @ g).norm() / (p @ g.norm(dim=1)).clamp_min(1e-12),
            negative_mass=(pair * ((u @ u.T) < 0)).sum() / pair.sum().clamp_min(1e-12),
        )
    return out


@torch.no_grad()
def probe(models, links, row, args, conflict=False, vocab=None, temperatures=None):
    """models are teacher, base, final. Everything is paired at the sequence level."""
    sl, tl = links
    pos = row["positions"]
    states, lasts = [], []
    for model in models:
        h, _, last, _ = capture(
            model, [row], model.get_output_embeddings().weight.device
        )
        states.append(h)
        lasts.append(last)
    device = sl["hidden"]["plan"].device
    z = targets_for(states[0], tl).to(device)
    teacher, base, final = models
    lt, lb, lf = [logits_at(m, h, pos).to(device) for m, h in zip(models, lasts)]
    labels = torch.tensor([row["ids"][i] for i in pos], device=device)
    if vocab is not None:
        labels = torch.searchsorted(vocab, labels)
        lt, lb, lf = [v.index_select(1, vocab) for v in (lt, lb, lf)]
    support = lb.topk(16).indices
    values = []
    layers = []
    for name, h, logits, head, last in [
        ("base", states[1], lb, final.lm_head, lasts[1]),
        ("final", states[2], lf, base.lm_head, lasts[2]),
    ]:
        v = {k: t.mean() for k, t in distribution(logits, lt, labels, support).items()}
        if temperatures is not None:
            temperatures[name] = probe_temperature.sweep(logits, lt, labels)
        swapped = (
            head(last[0, [j - 1 for j in pos]].to(head.weight.device))
            .float()
            .to(device)
        )
        if vocab is not None:
            swapped = swapped.index_select(1, vocab)
        v["swap_head_kl"] = kl(swapped.log_softmax(-1), lt.log_softmax(-1)).mean()
        v["swap_head_nll"] = F.cross_entropy(swapped, labels)
        local = {i: t.to(device) for i, t in h.items()}
        loss, _ = geometry_loss(local, [dict(z=z)], sl, args, device)
        v["link"] = loss / len(pos)
        for k, q in enumerate(SIGNALS):
            e = sl[q]
            specific = []
            for i in range(len(local) - 1):
                x = project(feature(local, i, q), e, i)
                y = (z[k].float() @ e["rotation"][i].mT) * e["scale"][i, :, None, None]
                metrics = transport(
                    x,
                    y,
                    e["plan"][i],
                    e["perm"][i],
                    sl["channel"],
                    args.norm_weight,
                    conflict,
                )
                layers.append(dict(model=name, signal=q, layer=i + 1, **metrics))
                if "specific" in metrics:
                    specific.append(metrics["specific"])
            if specific:
                v[q + "_specific"] = torch.stack(specific).mean()
        values.append(v)
    return [{k: float(t) for k, t in v.items()} for v in values], [
        {k: float(t) if torch.is_tensor(t) else t for k, t in r.items()} for r in layers
    ]


def objective_graph(student, teacher, links, row, args, vocab=None):
    """Full response. Compare gradients at decoder outputs including indirect paths."""
    sl, tl = links
    device = student.lm_head.weight.device
    seq = dict(ids=row["ids"], start=row["start"])
    pos = list(range(seq["start"], len(seq["ids"])))
    with torch.no_grad():
        h, _, last, _ = capture(
            teacher, [seq], teacher.get_output_embeddings().weight.device
        )
        z = targets_for(h, tl).to(device)
        p = logits_at(teacher, last, pos).to(device)
    inp = (
        student.get_input_embeddings()(torch.tensor([seq["ids"]], device=device))
        .detach()
        .requires_grad_()
    )
    outputs = []
    with ExitStack() as stack:
        for layer in blocks(student):
            stack.callback(
                layer.register_forward_hook(
                    lambda m, a, o: outputs.append(o[0] if isinstance(o, tuple) else o)
                ).remove
            )
        states, _, last, _ = capture(student, [seq], device, inputs=inp)
    loss, _ = geometry_loss(states, [dict(z=z)], sl, args, device)
    logits = logits_at(student, last, pos)
    if vocab is not None:
        logits = logits.index_select(1, vocab.to(device))
        p = p.index_select(1, vocab.to(device))
    top, ids = logits.topk(16)
    opd = (
        kl(top.log_softmax(-1), p.gather(1, ids).log_softmax(-1)).sum()
        * args.top16_weight
    )
    return loss, opd, [inp, *outputs]


def gradient_probe(student, teacher, links, row, args, vocab=None):
    """Compare gradients at decoder outputs including indirect paths."""
    loss, opd, sites = objective_graph(student, teacher, links, row, args, vocab)
    a = torch.autograd.grad(loss, sites, retain_graph=True)
    b = torch.autograd.grad(opd, sites)
    result = []
    for i, (u, v) in enumerate(zip(a, b)):
        u, v = u.float().flatten(), v.float().flatten()
        result.append(
            dict(
                layer=i,
                cos=float(F.cosine_similarity(u, v, dim=0)),
                link_norm=float(u.norm()),
                opd_norm=float(v.norm()),
            )
        )
    return result


@torch.no_grad()
def vocab_probe(models, valid, n):
    """Sampled anchors against all actual vocabulary entries, no V x V allocation."""
    ids = torch.tensor(sorted(valid))
    anchors = torch.randperm(len(ids), generator=torch.Generator().manual_seed(370))[:n]
    for part in ["input", "head"]:
        ref = None
        for model, name in zip(models, ["teacher", "base", "final"]):
            table = (
                model.get_input_embeddings()
                if part == "input"
                else model.get_output_embeddings()
            ).weight
            x = F.normalize(table[ids.to(table.device)].float(), dim=1)
            a = x[anchors.to(x.device)]
            g = (a @ a.T).cpu()
            neighbors = []
            for idx in anchors.split(64):
                idx = idx.to(x.device)
                scores = x[idx] @ x.T
                scores.scatter_(1, idx[:, None], -torch.inf)
                neighbors.append(scores.topk(10).indices.cpu())
            nn = torch.cat(neighbors)
            del x
            g = g.double()
            center = g - g.mean(0) - g.mean(1, keepdim=True) + g.mean()
            if ref is None:
                ref = (nn, center)

            def overlap(other):
                return float(
                    (nn[:, :, None] == other[:, None, :]).any(-1).float().mean()
                )

            yield dict(
                part=part,
                model=name,
                cka=float(
                    F.cosine_similarity(center.flatten(), ref[1].flatten(), dim=0)
                ),
                overlap10=overlap(ref[0]),
                shuffle10=overlap(ref[0].roll(1, 0)),
                rank_pr=float(
                    center.trace().square() / center.square().sum().clamp_min(1e-12)
                ),
            )


def summarize(rows, layers, grads):
    for group in sorted({r["group"] for r in rows}):
        rr = [r for r in rows if r["group"] == group]
        print(group, "n=", len(rr), "Run15 -> 370")
        for key in sorted(set().union(*(r["base"] for r in rr))):
            paired = [r for r in rr if key in r["base"] and key in r["final"]]
            a, b = [
                torch.tensor([r[m][key] for r in paired]) for m in ["base", "final"]
            ]
            line = f" {key:16} {a.mean():.4f} -> {b.mean():.4f}"
            if len(paired) >= 20:
                idx = torch.randint(
                    len(paired),
                    (2000, len(paired)),
                    generator=torch.Generator().manual_seed(370),
                )
                low, high = (b - a)[idx].mean(1).quantile(torch.tensor([0.025, 0.975]))
                line += f"  delta CI95 [{low:+.4f},{high:+.4f}]"
            print(line)
        for q in SIGNALS:
            for m in ["base", "final"]:
                subset = [
                    r
                    for r in layers
                    if (r["group"], r["model"], r["signal"]) == (group, m, q)
                ]
                metrics = [
                    "cos",
                    "ceiling",
                    "room",
                    "shifted_cos",
                    "mismatch",
                    "specific",
                    "uncorrelated",
                    "coherence",
                    "negative_mass",
                ]
                print(
                    q,
                    m,
                    *[
                        f"{k}={mean(r[k] for r in subset if k in r):.3f}"
                        for k in metrics
                        if any(k in r for r in subset)
                    ],
                )
        for m in ["base", "final"]:
            subset = [r for r in grads if (r["group"], r["model"]) == (group, m)]
            if subset:
                last = max(r["layer"] for r in subset)
                for i in [0, last // 2, last]:
                    g = [r for r in subset if r["layer"] == i]
                    ratio = mean(r["link_norm"] for r in g) / max(
                        1e-12, mean(r["opd_norm"] for r in g)
                    )
                    print(
                        f"grad {group} {m} n={len(g)} site={i} cos={mean(r['cos'] for r in g):+.3f} Link/OPD={ratio:.3f}"
                    )


def replay(folder):
    def read(name):
        return [
            json.loads(line)
            for line in (folder / (name + ".jsonl")).read_text().splitlines()
        ]

    scores = read("paired")
    layers = read("layers")
    grads = read("gradients") if (folder / "gradients.jsonl").exists() else []
    scales = read("temperature")
    if [(r["group"], r["index"]) for r in scores] != [
        (r["group"], r["index"]) for r in scales
    ]:
        raise ValueError("Temperature and paired results do not match")
    save_summary(folder, scores, layers, grads, scales)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument(
        "--devices",
        nargs=3,
        default=["cuda:1", "cuda:2", "cuda:3"],
        metavar=("TEACHER", "BASE", "FINAL"),
    )
    parser.add_argument("--cal", type=int, default=64)
    parser.add_argument("--positions", type=int, default=32)
    parser.add_argument("--anchors", type=int, default=1024)
    parser.add_argument(
        "--grad",
        type=int,
        default=4,
        help="Short examples per group for residual gradient probes",
    )
    parser.add_argument(
        "--edges", type=int, default=6, help="Examples per group for local edge VJPs"
    )
    parser.add_argument(
        "--tasks",
        type=Path,
        help="JSON object mapping category to [[prompt,reference],...]",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument(
        "--replay",
        type=Path,
        help="Rebuild a temperature run summary from saved JSONL files",
    )
    parser.add_argument(
        "--weight-blocks",
        type=int,
        nargs="+",
        help="Only probe parameter gradients in these 1-based blocks",
    )
    parser.add_argument("--temperature-test", action="store_true")
    opt = parser.parse_args()
    if opt.replay:
        return replay(opt.replay)
    if opt.temperature_test and opt.cal < 2:
        parser.error("Temperature split requires at least two calibration responses")
    if (
        min(opt.cal, opt.grad, opt.edges, opt.anchors) < 0
        or not 1 <= opt.positions <= 128
    ):
        parser.error("Counts must be nonnegative and positions in 1..128")
    args = SimpleNamespace(**json.loads((opt.run / "args.json").read_text()))
    root = Path(args.link).parent
    teacher = json.loads((root / "manifest.json").read_text())["args"]["teacher"]
    paths = [teacher, args.student, str(opt.run / f"step_{args.steps:05d}")]
    sl = load_link(args.link, "student", opt.devices[1], args.student)
    tl = load_link(args.link, "teacher", opt.devices[0], teacher)
    if sl["digest"] != args.link_digest or args.objective != "link-top16":
        raise ValueError("Wrong objective or Link file")
    from transformers import AutoTokenizer

    tokenizers = [
        AutoTokenizer.from_pretrained(p, trust_remote_code=True) for p in paths
    ]
    tok = tokenizers[1]
    for t in tokenizers:
        check_same_vocab(tok, t)
    rows = list(examples(tok, root, opt.cal, opt.tasks))
    opt.out.mkdir(parents=True, exist_ok=False)
    (opt.out / "settings.json").write_text(
        json.dumps(
            dict(options=vars(opt), models=paths, link=sl["digest"]), default=str
        )
    )
    report = json.loads((root / "report.json").read_text())
    for name in ["student", "teacher"]:
        for q in SIGNALS:
            print("PCA", name, q, round(mean(report[name]["evr"][q]), 4))
    models = []
    for path, device in zip(paths, opt.devices):
        print("Loading", path, device, flush=True)
        model = load_model(path, device)
        patch_model(model, chunk_tokens=256)
        for _, block in moe_blocks(model):
            block.gate.float()
        models.append(model.eval().requires_grad_(False))

    def write(name, r):
        with (opt.out / (name + ".jsonl")).open("a") as f:
            print(json.dumps(r, allow_nan=False), file=f)

    shared = set(tok.get_vocab().values())
    for model in models:
        if max(shared) >= min(
            model.get_input_embeddings().weight.size(0),
            model.get_output_embeddings().weight.size(0),
        ):
            raise ValueError("Tokenizer IDs outside model vocabulary")
    vocab = torch.tensor(sorted(shared), device=opt.devices[1])
    if opt.weight_blocks:
        from probe_weights import run

        return run(models, sl, tl, rows, args, opt, vocab, write)
    if opt.anchors:
        valid = shared - set(tok.all_special_ids)
        for r in vocab_probe(models, valid, opt.anchors):
            write("vocab", r)
            print(r, flush=True)
    scores, layers, grads = [], [], []
    scales = []
    for group, i, row in rows:
        positions = row.get("positions", list(range(row["start"], len(row["ids"]))))
        n = min(len(positions), opt.positions)
        row["positions"] = [
            positions[(2 * j + 1) * len(positions) // (2 * n)] for j in range(n)
        ]
        meta = dict(group=group, index=i, id=row.get("id"), positions=n)
        record = meta.copy() if opt.temperature_test else None
        (base, final), details = probe(
            models, (sl, tl), row, args, i < opt.edges, vocab, record
        )
        if record is not None:
            write("temperature", record)
            scales.append(record)
        scores.append(dict(**meta, base=base, final=final))
        write("paired", scores[-1])
        for r in details:
            layers.append(dict(**meta, **r))
            write("layers", layers[-1])
        if i % 8 == 0:
            print(group, i, flush=True)
    summarize(scores, layers, [])
    print("Forward probes complete", flush=True)
    if opt.grad:
        counts = {}
        final_link = load_link(args.link, "student", opt.devices[2])
        # Bound autograd memory. Use the complete response, including the first prediction.
        for group, i, row in rows:
            if (
                len(row["ids"]) > 512
                or len(row["ids"]) - row["start"] > 96
                or counts.get(group, 0) >= opt.grad
            ):
                continue
            counts[group] = counts.get(group, 0) + 1
            for name, m in zip(["base", "final"], models[1:]):
                local = final_link if name == "final" else sl
                for r in gradient_probe(m, models[0], (local, tl), row, args, vocab):
                    grads.append(dict(group=group, index=i, model=name, **r))
                    write("gradients", grads[-1])
                del local
    save_summary(opt.out, scores, layers, grads, scales)


def save_summary(folder, scores, layers, grads, scales):
    from contextlib import redirect_stdout
    import io

    buf = io.StringIO()
    with redirect_stdout(buf):
        summarize(scores, layers, grads)
        offset = buf.tell()
        if scales:
            probe_temperature.report(scales)
    (folder / "summary.txt").write_text(buf.getvalue())
    if scales:
        print(buf.getvalue()[offset:], end="")
    print(*[s for s in buf.getvalue().splitlines() if s.startswith("grad ")], sep="\n")
    print("Done", folder)


if __name__ == "__main__":
    main()
