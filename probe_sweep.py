"""Frozen block restoration and last-block PCA versus the language head."""

import copy
from contextlib import contextmanager, ExitStack
import json
from statistics import mean
import torch
import torch.nn.functional as F
from features import blocks
from geometry import load_link
from probe_readout import hidden, positions, metrics, readout


def variants(n):
    for part in ("block", "attention", "mlp"):
        for i in range(n):
            yield f"{part}_{i + 1:02d}", part, [i]
        yield part + "_all", part, range(n)
    for k in (2, 4, 6, 8, 12):
        if k < n:
            yield f"first_{k}", "block", range(k)
            yield f"last_{k}", "block", range(n - k, n)


@contextmanager
def restore(model, donor, part, indices):
    layers = model.model.layers
    with ExitStack() as stack:
        for i in indices:
            if part == "block":
                stack.callback(layers.__setitem__, i, layers[i])
                layers[i] = donor[i]
            else:
                attr = (
                    "self_attn"
                    if part == "attention" and not hasattr(layers[i], part)
                    else part
                )
                stack.callback(setattr, layers[i], attr, getattr(layers[i], attr))
                setattr(layers[i], attr, getattr(donor[i], attr))
        yield


def gram(w, ids, unit=False):
    # Center over vocabulary to discard common logit offsets.
    total = torch.zeros(w.shape[1], device=w.device)
    g = torch.zeros(len(total), len(total), device=w.device)
    for part in ids.split(4096):
        x = w[part].float()
        if unit:
            x = F.normalize(x, dim=1)
        total += x.sum(0)
        g.addmm_(x.T, x)
    return g - torch.outer(total, total) / len(ids)


def spectrum(g, bases, drift=None):
    vals, vec = torch.linalg.eigh(g.cpu().double())
    vals = vals.flip(0).clamp_min(0)
    vec = vec.flip(1)
    energy = vals / vals.sum()
    result = dict(
        rank_pr=float(1 / energy.square().sum()),
        singular=vals.sqrt().tolist(),
        energy={
            str(k): float(energy[:k].sum())
            for k in (1, 8, 32, 128, 256)
            if k <= len(vals)
        },
    )
    for name, b in bases.items():
        basis = torch.linalg.qr(b.cpu().double(), mode="reduced").Q
        result[name] = float(energy @ (vec.T @ basis).square().sum(1))
    if drift is not None:
        coeff = (drift.cpu().double() @ vec).square().sum(0)
        for key, z in [("drift", coeff), ("output_drift", coeff * vals)]:
            result[key] = {
                k: float(z[: int(k)].sum() / z.sum().clamp_min(1e-20))
                for k in result["energy"]
            }
    return result


def analyze(models, test, vocab, opt):
    teacher, base, link = models
    proj = load_link(opt.adapter / "link.pt", "student", "cpu")
    tp = load_link(opt.adapter / "link.pt", "teacher", "cpu")
    before, after = [], []
    for group, i, row in test:
        if group != "cal_val":
            continue
        pos = positions(row, opt.positions)
        a, b = hidden(base, row, pos)
        c, d = hidden(link, row, pos)
        before.append((F.normalize(c) - F.normalize(a.to(c))).cpu())
        after.append((d - b.to(d)).cpu())
    records = {}
    for role, model, p in [("student", base, proj), ("teacher", teacher, tp)]:
        w = model.get_output_embeddings().weight
        ids = vocab.to(w.device)
        gain = model.model.norm.weight.float()
        bases = {q: p[q]["basis"][-1] for q in ["hidden", "delta"]}
        raw = gram(w, ids)
        for kind in ("unit_rows", "head", "head_gain"):
            if kind == "unit_rows":
                g = gram(w, ids, unit=True)
            elif kind == "head":
                g = raw
            else:
                g = raw * gain[None, :] * gain[:, None]
            delta = None
            if role == "student" and kind != "unit_rows":
                delta = torch.cat(before if kind == "head_gain" else after)
            s = spectrum(g, bases if kind == "head_gain" else {}, delta)
            if kind == "head_gain":
                s["isotropic"] = bases["hidden"].shape[1] / w.shape[1]
            records[role + "_" + kind] = s
            print(
                role,
                kind,
                json.dumps({k: v for k, v in s.items() if k != "singular"}),
                flush=True,
            )
            (opt.out / "spectra.json").write_text(json.dumps(records, allow_nan=False))
    del g
    # Actual centered-logit energy removed by projecting out the PCA component
    # of the pre-norm change and recomputing the nonlinear norm.
    w = link.get_output_embeddings().weight
    g = gram(w, vocab)
    basis = proj["hidden"]["basis"][-1].to(w.device).float()

    def read_delta(x, y):
        norm = link.model.norm
        z = norm(x.float()).float() - norm(y.float()).float()
        return ((z @ g) * z).sum(-1).clamp_min(0).sum()

    energy = []
    for group, i, row in test:
        pos = positions(row, opt.positions)
        a = hidden(base, row, pos)[0].to(w.device)
        x = hidden(link, row, pos)[0]
        d = x - a
        u = (d @ basis) @ basis.T
        energy.append(
            dict(
                group=group,
                index=i,
                delta=float(d.square().sum()),
                projected=float(u.square().sum()),
                total=float(read_delta(x, a)),
                residual=float(read_delta(x - u, a)),
            )
        )
    (opt.out / "projection.json").write_text(json.dumps(energy, allow_nan=False))
    lines = []
    for group in sorted({r["group"] for r in energy}):
        rows = [r for r in energy if r["group"] == group]

        def ratio(k, j):
            return sum(r[k] for r in rows) / max(1e-20, sum(r[j] for r in rows))

        lines.append(
            " ".join(
                map(
                    str,
                    (
                        group,
                        "PCA drift fraction",
                        round(ratio("projected", "delta"), 4),
                        "remaining logit energy",
                        round(ratio("residual", "total"), 4),
                    ),
                )
            )
        )
        print(lines[-1], flush=True)

    return lines


def summarize(rows):
    lines = []
    for group in sorted({r["group"] for r in rows}):
        subset = [r["scores"] for r in rows if r["group"] == group]
        keys = ["base_kl", "teacher_kl", "reverse_kl", "nll", "top1_base"]
        lines.append(
            f"{group} n={len(subset)} variant "
            + " ".join(keys)
            + " delta_teacher_vs_link50 [CI95]"
        )
        idx = torch.randint(
            len(subset),
            (2000, len(subset)),
            generator=torch.Generator().manual_seed(50),
        )
        for name in subset[0]:
            diff = torch.tensor(
                [r[name]["teacher_kl"] - r["link50"]["teacher_kl"] for r in subset],
                dtype=torch.float64,
            )
            ci = ""
            if len(subset) >= 20:
                lo, hi = (
                    diff[idx]
                    .mean(1)
                    .quantile(torch.tensor([0.025, 0.975], dtype=diff.dtype))
                )
                ci = f" [{lo:+.4f},{hi:+.4f}]"
            lines.append(
                f"{name:15} "
                + " ".join(f"{mean(r[name][k] for r in subset):.4f}" for k in keys)
                + f" {diff.mean():+.4f}"
                + ci
            )
    return "\n".join(lines)


@torch.no_grad()
def run(models, test, vocab, opt):
    teacher, base, link = models
    projection_lines = analyze(models, test, vocab, opt)
    donor = [copy.deepcopy(block).to(vocab.device) for block in blocks(base)]
    rows = []
    with (opt.out / "sweep.jsonl").open("w") as f:
        for group, i, row in test:
            pos = positions(row, opt.positions)
            labels = torch.searchsorted(
                vocab, torch.tensor([row["ids"][j] for j in pos], device=vocab.device)
            )
            b = hidden(base, row, pos)[1].to(vocab.device)
            logits = readout(base, b, vocab)
            t = readout(teacher, hidden(teacher, row, pos)[1], vocab)

            def score(h):
                return metrics(h, b, readout(link, h, vocab), logits, t, labels)

            result = dict(run15=score(b), link50=score(hidden(link, row, pos)[1]))
            for name, part, indices in variants(len(donor)):
                with restore(link, donor, part, indices):
                    result[name] = score(hidden(link, row, pos)[1])
            r = dict(
                group=group,
                index=i,
                id=row.get("id"),
                scores={
                    name: {k: float(v) for k, v in m.items()}
                    for name, m in result.items()
                },
            )
            rows.append(r)
            print(json.dumps(r, allow_nan=False), file=f, flush=True)
            if i % 4 == 0:
                print(group, i, flush=True)
    report = summarize(rows)
    (opt.out / "summary.txt").write_text(report + "\n")
    lines = [
        "# Link-50 · A i B",
        "",
        "## B · Udział energii w pierwszych k kierunkach",
        "",
        "|Model i wariant|PR|k=1|8|32|128|256|PCA hidden|PCA delta|d/H|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, s in json.loads((opt.out / "spectra.json").read_text()).items():
        fields = [
            s["rank_pr"],
            *[s["energy"].get(str(k)) for k in (1, 8, 32, 128, 256)],
            s.get("hidden"),
            s.get("delta"),
            s.get("isotropic"),
        ]
        lines.append(
            "|"
            + key
            + "|"
            + "|".join("—" if v is None else f"{v:.5f}" for v in fields)
            + "|"
        )
        for field in ("drift", "output_drift"):
            if field in s:
                lines.append(
                    "|"
                    + key
                    + " "
                    + field
                    + "|—|"
                    + "|".join(
                        f"{s[field].get(str(k), 0):.5f}" for k in (1, 8, 32, 128, 256)
                    )
                    + "|—|—|—|"
                )
    lines.extend(
        [
            "",
            "## B · Zmiana stanów i logitów",
            "",
            "```text",
            *projection_lines,
            "```",
            "",
            "## A · Przywracanie bloków",
            "",
            "```text",
            report,
            "```",
        ]
    )
    (opt.out / "results.md").write_text("\n".join(lines) + "\n")
    print(report.split("\nchat n=")[0], flush=True)
