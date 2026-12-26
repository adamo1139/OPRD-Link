"""D20–21. Teacher forcing on cached Run15 responses and fixed Polish examples."""

import argparse
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from common import check_same_vocab, read_jsonl
from features import capture, feature
from link_v3 import load, project
from probe_components import device, load as model_load
from probe_domains import additional
from probe_v03 import select
from publish_v03 import RUN


def geometry(x):
    # [layer, observation, channel]. Nonzero covariance eigenvalues via sample Gram.
    x = x.float()
    x = x - x.mean(1, keepdim=True)
    gram = x @ x.mT / (x.size(1) - 1)
    eig = torch.linalg.eigvalsh(gram.cpu().double()).flip(1).clamp_min(0)
    p = eig / eig.sum(1, keepdim=True).clamp_min(1e-30)
    return F.normalize(gram.flatten(1), dim=1), dict(
        trace=eig.sum(1),
        rank_pr=torch.where(p.sum(1) > 0, 1 / p.square().sum(1), 0),
        effective_rank=torch.where(
            p.sum(1) > 0, (-torch.special.xlogy(p, p).sum(1)).exp(), 0
        ),
        spectrum=eig,
    )


def compare(x, y):
    a, metrics = geometry(x)
    b, _ = geometry(y)
    metrics["cka"] = (a * b).sum(1)
    k = min(10, x.size(1) - 1)

    def neighbors(z):
        u = F.normalize(z.float(), dim=-1)
        sim = u @ u.mT
        sim.diagonal(dim1=1, dim2=2).fill_(-torch.inf)
        return sim.topk(k).indices

    metrics["overlap"] = (
        (neighbors(x).unsqueeze(-1) == neighbors(y).unsqueeze(-2))
        .any(-1)
        .float()
        .mean((1, 2))
    )
    return metrics


def ent(p):
    return -torch.special.xlogy(p, p).sum(-1)


def inspect(model, link, row, vocab, blank, eos):
    dev = device(model)
    start = row["start"]
    # Include the last prompt position only for the first-token lens.
    seq = dict(row, positions=list(range(start - 1, len(row["ids"]))))
    states, aux, last, _ = capture(model, [seq], dev, extras=True)
    sites = link["sites"]
    h = torch.stack([states[i] for i in sites])
    z = project({i: states[i][1:] for i in sites}, [row], link)
    idx = (
        torch.linspace(1, h.size(1) - 1, min(4, h.size(1) - 1), device=dev)
        .round()
        .long()
    )
    views = dict(prompt=h[:, :1], hidden=h[:, idx], anchors=z[:, idx - 1])
    for name in ("attention", "ffn"):
        views[name] = torch.stack([feature(states, i, name, aux)[idx] for i in sites])
    routes = {}
    for j, i in enumerate(sites):
        if "routing" in aux[i]:
            p = F.normalize(aux[i]["routing"][1:].float(), p=1, dim=-1)
            routes[j] = torch.stack(
                [ent(p).mean(), ent(p.mean(0)), (p.sum(0) > 0).sum()]
            )
    head = model.get_output_embeddings()

    def logits(t):
        return head(t).float().index_select(-1, vocab).log_softmax(-1)

    lens = logits(model.model.norm(h[:, 0])).exp()
    stats = torch.stack(
        [lens[:, blank].sum(1), lens[:, eos], ent(lens), vocab[lens.argmax(1)]], 1
    )
    # Position start-1 predicts the first response token.
    lp = torch.cat([logits(chunk) for chunk in last[0, start - 1 : -1].split(32)])
    return views, z, lp, stats, routes


def drift(base, final):
    ref = dict(base.named_parameters())
    result = {}
    for key, v in final.named_parameters():
        w = ref.pop(key)
        group = key
        if key.startswith("model.layers."):
            group = ".".join(key.split(".")[:4])
        sums = result.setdefault(
            group, torch.zeros(2, device=v.device, dtype=torch.double)
        )
        for x, y in zip(w.flatten().split(4000000), v.flatten().split(4000000)):
            x = x.to(v.device).float()
            sums += torch.stack([x.square().sum(), (y.float() - x).square().sum()])
    if ref:
        raise ValueError("Parameter mismatch")
    return {
        k: dict(
            base_norm=a**0.5, delta_norm=b**0.5, relative=(b / a) ** 0.5 if a else None
        )
        for k, t in result.items()
        for a, b in [t.tolist()]
    }


def evaluate(models, links, rows, devices, ids, blank, eos, candidate="wc1000"):
    work = devices[1]
    vocab = [ids.to(d) for d in devices]
    cache = [{} for _ in models]
    outputs = []
    for n, r in enumerate(rows):
        if n % 8 == 0:
            print(n, len(rows), flush=True)
        record = {}
        for i, (m, link) in enumerate(zip(models, links)):
            views, z, lp, lens, route = inspect(m, link, r, vocab[i], blank, eos)
            for key, x in views.items():
                cache[i].setdefault(key, []).append(x.to(work))
            z, lp = z.to(work), lp.to(work)
            if i == 0:
                target, teacher = z, lp
                labels = torch.searchsorted(
                    ids.to(work), torch.tensor(r["ids"][r["start"] :], device=work)
                )
            kl = (teacher.exp() * (teacher - lp)).sum(1)
            nll = -lp.gather(1, labels[:, None]).flatten()
            record[("teacher", "run15", candidate)[i]] = dict(
                wc=(z - target).square().mean((1, 2)).tolist(),
                lens=lens.tolist(),
                routing={j: t.tolist() for j, t in route.items()},
                nll=nll.mean().item(),
                forward_kl=kl.mean().item(),
                first_nll=nll[0].item(),
                first_kl=kl[0].item(),
                tokens=len(nll),
                **{
                    f"nll_after_{k}": nll[k:].mean().item()
                    for k in (1, 8, 32)
                    if len(nll) > k
                },
            )
        outputs.append(record)
    measures = {}
    for key in list(cache[0]):
        x = [torch.cat(c.pop(key), 1) for c in cache]
        measures[key] = {}
        for name, value in zip(("teacher", "run15", candidate), x):
            metrics = compare(value, x[0]) if name != "teacher" else geometry(value)[1]
            measures[key][name] = {k: v.tolist() for k, v in metrics.items()}
    return dict(rows=outputs, views=measures)


def report(name, data, candidate="wc1000"):
    lines = [f"## {name} (n={len(data['rows'])})", "", "~~~text"]
    for model in ("teacher", "run15", candidate):
        rows = [r[model] for r in data["rows"]]
        values = [f"WC={mean(mean(r['wc']) for r in rows):.7f}"]
        for key in (
            "forward_kl",
            "nll",
            "first_kl",
            "first_nll",
            "nll_after_1",
            "nll_after_8",
            "nll_after_32",
        ):
            sample = [r[key] for r in rows if key in r]
            if sample:
                values.append(f"{key}={mean(sample):.5f}({len(sample)})")
        lines.append(model + " " + " ".join(values))
    lines += ["", "model layer WC_MSE P(space) P(end) H_lens H_gate H_usage"]
    for model in ("teacher", "run15", candidate):
        rows = [r[model] for r in data["rows"]]
        for j in range(len(rows[0]["wc"])):
            vals = [mean(r["wc"][j] for r in rows)]
            vals.extend(mean(r["lens"][j][k] for r in rows) for k in range(3))
            if j in rows[0]["routing"]:
                vals.extend(mean(r["routing"][j][k] for r in rows) for k in range(2))
            lines.append(f"{model} {j + 1:02d} " + " ".join(f"{v:.6g}" for v in vals))
    lines += ["", "view model layer CKA overlap PR rank trace"]
    for view, models in data["views"].items():
        for model, d in models.items():
            for j in range(len(d["trace"])):
                vals = [
                    f"{d[k][j]:.6g}" if k in d else "-"
                    for k in ("cka", "overlap", "rank_pr", "effective_rank", "trace")
                ]
                lines.append(f"{view} {model} {j + 1:02d} " + " ".join(vals))
    return "\n".join(lines + ["~~~", ""])


@torch.no_grad()
def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--sft",
        type=Path,
        help="SFT checkpoint to compare against Run15 using original WC adapter",
    )
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument(
        "--adapter", type=Path, default=RUN.parents[1] / "adapter/white-v03.pt"
    )
    parser.add_argument("--devices", nargs=3, default=["cuda:1", "cuda:2", "cuda:3"])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    args.out.mkdir(parents=True, exist_ok=False)
    meta = torch.load(args.adapter, map_location="cpu", weights_only=True, mmap=True)
    settings = json.loads((Path(meta["d9"]) / "settings.json").read_text())
    opt = SimpleNamespace(**settings["options"])
    folder = Path(opt.adapter)
    paths = json.loads((folder / "manifest.json").read_text())["args"]
    candidate = "sft20k" if args.sft else "wc1000"
    paths = [
        paths["teacher"],
        paths["student"],
        str(args.sft or args.run / "step_01000"),
    ]
    groups = {"cal_val": select(read_jsonl(folder / "sequences.jsonl"), opt)[-1]}
    if [r["id"] for r in groups["cal_val"]] != settings["splits"]["val"]:
        raise ValueError("D9 validation mismatch")
    tok = AutoTokenizer.from_pretrained(paths[1], trust_remote_code=True)
    for i in (0, 2):
        check_same_vocab(
            tok, AutoTokenizer.from_pretrained(paths[i], trust_remote_code=True)
        )
    for split, name, row in additional(tok):
        if split == "test":
            groups.setdefault(name, []).append(row)
    ids = torch.tensor(sorted(set(tok.get_vocab().values())))
    blank = [j for j, t in enumerate(ids.tolist()) if tok.decode([t]).isspace()]
    eos = ids.tolist().index(tok.get_vocab()["<|im_end|>"])
    links = [
        load(args.adapter, role, d, p if i < 2 else None)
        for i, (role, d, p) in enumerate(
            zip(("teacher", "student", "student"), args.devices, paths)
        )
    ]
    if (
        links[0]["digest"]
        != json.loads((args.run / "args.json").read_text())["link_digest"]
    ):
        raise ValueError("Adapter differs from training")
    models = [model_load(p, d) for p, d in zip(paths, args.devices)]

    def write(name, obj):
        (args.out / name).write_text(json.dumps(obj, allow_nan=False, indent=2))

    write(
        "settings.json",
        dict(
            paths=paths,
            edges=meta["edges"],
            digest=links[0]["digest"],
            limit=args.limit,
        ),
    )
    write("drift.json", drift(*models[1:]))
    with (args.out / "results.md").open("w") as f:
        print("# D20–D21\n\nTeacher blocks in student order", meta["edges"][1:], file=f)
        for name, rows in groups.items():
            print(name, flush=True)
            rows = rows[: args.limit]
            if len(rows) < 2:
                raise ValueError("Need at least two prompts")
            data = evaluate(
                models, links, rows, args.devices, ids, blank, eos, candidate
            )
            write(name + ".json", data)
            print(report(name, data, candidate), file=f, flush=True)
    print("Done", args.out)


if __name__ == "__main__":
    main()
