"""Frozen Link-50 readout interventions on matched next-token prefixes."""

import argparse
import copy
from contextlib import contextmanager, redirect_stdout
import io
import json
from pathlib import Path
import random

import torch
import torch.nn.functional as F

from common import load_model, read_jsonl, check_same_vocab
from features import blocks
from geometry import file_hash
from moe_fast import patch_model, moe_blocks
from probe_link import examples, kl
from publish_checkpoint import FILES
from publish_recovery import LINK, LINK_REPO, WEIGHTS

ROOT = LINK.parents[2]


def resolve_link(folder, download):
    receipt = LINK.parent / "hf_verified.json"
    saved = json.loads(receipt.read_text()) if receipt.exists() else None
    if not (folder / WEIGHTS).is_file() and folder == LINK:
        rolling = LINK.parent / "rolling" / LINK.name
        if (rolling / WEIGHTS).is_file():
            folder = rolling
        elif download:
            from huggingface_hub import snapshot_download

            rev = None
            if saved:
                rev = saved["url"].split("/")[-1]
                if saved["url"] != f"https://huggingface.co/{LINK_REPO}/tree/{rev}":
                    raise ValueError("Unexpected HF receipt")
            folder = Path(
                snapshot_download(
                    LINK_REPO,
                    revision=rev,
                    allow_patterns=list(FILES),
                    cache_dir=str(ROOT / "hf-cache"),
                )
            )
    if not (folder / WEIGHTS).is_file():
        raise FileNotFoundError(
            f"Missing Link-50 at {folder}. Use --download or --link50 PATH"
        )
    digest = file_hash(folder / WEIGHTS)
    if saved and digest != saved["sha256"]:
        raise ValueError("Link-50 differs from verified upload")
    return folder, digest


def positions(row, n):
    start, end = row["start"], len(row["ids"])
    if not 0 < start < end:
        raise ValueError("Invalid response")
    count = min(n, end - start)
    return [start + (2 * i + 1) * (end - start) // (2 * count) for i in range(count)]


@torch.no_grad()
def hidden(model, row, pos, embedding=None):
    device = model.get_output_embeddings().weight.device
    ids = torch.tensor([row["ids"]], device=device)
    index = torch.tensor(pos, device=device) - 1
    kwargs = dict(input_ids=ids)
    if embedding is not None:
        kwargs = dict(
            inputs_embeds=embedding(ids.to(embedding.weight.device)).to(device)
        )
    before = []

    def hook(m, args, output):
        x = output[0] if isinstance(output, tuple) else output
        before.append(x[0, index].float())

    handle = blocks(model)[-1].register_forward_hook(hook)
    try:
        last = model.model(
            **kwargs, attention_mask=torch.ones_like(ids), use_cache=False
        ).last_hidden_state
    finally:
        handle.remove()
    return before[0], last[0, index].float()


def alignments(x, y):
    # Row-vector convention. The orthogonal map includes reflections.
    def rotation(a, b):
        u, _, vh = torch.linalg.svd(a.double().T @ b.double(), full_matrices=False)
        return (u @ vh).float()

    mx, my = x.mean(0), y.mean(0)
    return dict(
        rotation=rotation(x, y), centered=rotation(x - mx, y - my), mx=mx, my=my
    )


def transform(x, fit):
    centered = x - fit["mx"]
    return dict(
        rotate=x @ fit["rotation"],
        shift=centered + fit["my"],
        centered=centered @ fit["centered"] + fit["my"],
    )


@contextmanager
def swap_last(model, replacement):
    layers = model.model.layers
    i = len(blocks(model)) - 1
    original = layers[i]
    layers[i] = replacement
    try:
        yield
    finally:
        layers[i] = original


def readout(model, h, vocab):
    head = model.get_output_embeddings()
    return (
        head(h.to(head.weight))
        .float()
        .index_select(1, vocab.to(head.weight.device))
        .to(vocab.device)
    )


def metrics(x, y, q, b, t, labels):
    lp = q.log_softmax(-1)
    ref = b.log_softmax(-1)
    teach = t.log_softmax(-1)

    def rms(z):
        return z.square().mean(-1).sqrt().mean()

    return dict(
        cos=F.cosine_similarity(x, y).mean(),
        hidden_norm=x.norm(dim=-1).mean(),
        logit_rms=rms(q),
        logit_std=rms(q - q.mean(-1, keepdim=True)),
        logit_drift=rms((q - b) - (q - b).mean(-1, keepdim=True)),
        base_kl=kl(ref, lp).mean(),
        top1_base=(b.argmax(1) == q.argmax(1)).float().mean(),
        teacher_kl=kl(teach, lp).mean(),
        reverse_kl=kl(lp, teach).mean(),
        entropy=-(lp.exp() * lp).sum(-1).mean(),
        nll=F.nll_loss(lp, labels),
    )


@torch.no_grad()
def evaluate(base, link, teacher, row, pos, vocab, fit, replacement):
    emb = base.get_input_embeddings()
    b0, b = hidden(base, row, pos)
    x0, x = hidden(link, row, pos)
    device = vocab.device
    b0, b, x0, x = [v.to(device) for v in (b0, b, x0, x)]
    variants = dict(run15=(b0, b), link50=(x0, x), embed=hidden(link, row, pos, emb))
    with swap_last(link, replacement):
        variants["last"] = hidden(link, row, pos)
        variants["both"] = hidden(link, row, pos, emb)
    for name, value in transform(x, fit).items():
        variants[name] = (x0, value)
    labels = torch.tensor([row["ids"][i] for i in pos], device=device)
    labels = torch.searchsorted(vocab, labels)
    logits = readout(base, b, vocab)
    t = readout(teacher, hidden(teacher, row, pos)[1], vocab)
    out = {}
    for name, (before, after) in variants.items():
        before, after = before.to(device), after.to(device)
        q = logits if name == "run15" else readout(link, after, vocab)
        m = metrics(after, b, q, logits, t, labels)
        m.update(
            pre_cos=F.cosine_similarity(before, b0).mean(),
            pre_norm=before.norm(dim=-1).mean(),
        )
        out[name] = {k: float(v) for k, v in m.items()}
    return out


def summary(rows):
    for group in sorted({r["group"] for r in rows}):
        rr = [r["scores"] for r in rows if r["group"] == group]
        print(group, "n", len(rr))
        keys = "pre_cos cos hidden_norm logit_std logit_drift base_kl top1_base teacher_kl reverse_kl entropy nll".split()
        print("variant", *keys)
        for name in rr[0]:
            print(name, *[f"{sum(r[name][k] for r in rr) / len(rr):.4f}" for k in keys])
        if len(rr) >= 20:
            idx = torch.randint(
                len(rr), (2000, len(rr)), generator=torch.Generator().manual_seed(50)
            )
            print("Paired delta vs link50, mean [95% bootstrap interval]")
            for name in rr[0]:
                if name in ("run15", "link50"):
                    continue
                fields = []
                for k in ["base_kl", "teacher_kl", "nll"]:
                    d = torch.tensor([r[name][k] - r["link50"][k] for r in rr])
                    lo, hi = d[idx].mean(1).quantile(torch.tensor([0.025, 0.975]))
                    fields.append(f"{k}={d.mean():+.4f} [{lo:+.4f},{hi:+.4f}]")
                print(name, *fields)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, default=ROOT / "adapter")
    parser.add_argument("--link50", type=Path, default=LINK)
    parser.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing Link-50 from its HF archive",
    )
    parser.add_argument(
        "--devices",
        nargs=3,
        default=["cuda:1", "cuda:2", "cuda:3"],
        metavar=("TEACHER", "BASE", "LINK"),
    )
    parser.add_argument("--fit", type=int, default=256)
    parser.add_argument("--cal", type=int, default=128)
    parser.add_argument("--positions", type=int, default=32)
    parser.add_argument("--tasks", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Run spectra and layer restoration instead of Procrustes",
    )
    opt = parser.parse_args()
    if min(opt.fit, opt.cal, opt.positions) < 1 or opt.positions > 128:
        parser.error("Use positive sample counts and 1..128 positions")
    manifest = json.loads((opt.adapter / "manifest.json").read_text())
    folder, digest = resolve_link(opt.link50, opt.download)
    paths = [manifest["args"]["teacher"], manifest["args"]["student"], str(folder)]
    from transformers import AutoTokenizer

    tt, tok, lt = [
        AutoTokenizer.from_pretrained(p, trust_remote_code=True) for p in paths
    ]
    check_same_vocab(tok, tt)
    check_same_vocab(tok, lt)
    test = list(examples(tok, opt.adapter, opt.cal, opt.tasks))
    held = {tuple(r["ids"][: r["start"]]) for _, _, r in test}
    pool = [
        r
        for r in read_jsonl(opt.adapter / "sequences.jsonl")
        if r["split"] == "fit" and tuple(r["ids"][: r["start"]]) not in held
    ]
    fit_rows = [] if opt.sweep else random.Random(50).sample(pool, opt.fit)
    opt.out.mkdir(parents=True, exist_ok=False)
    (opt.out / "settings.json").write_text(
        json.dumps(
            dict(
                options=vars(opt),
                models=paths,
                link50_sha256=digest,
                fit_ids=[r["id"] for r in fit_rows],
            ),
            default=str,
        )
    )
    models = []
    for path, device in zip(paths, opt.devices):
        print("Loading", path, device, flush=True)
        model = load_model(path, device)
        patch_model(model, chunk_tokens=256)
        for _, block in moe_blocks(model):
            block.gate.float()
        models.append(model.eval().requires_grad_(False))
    teacher, base, link = models
    for a, b in [
        (base.model.norm, link.model.norm),
        (base.get_output_embeddings(), link.get_output_embeddings()),
    ]:
        if not torch.equal(a.weight, b.weight.to(a.weight.device)):
            raise ValueError(
                "Final norm or head differs from Run15. Check Link-50 path."
            )
    print("Final norm and head equal in loaded precision", flush=True)
    vocab = torch.tensor(sorted(set(tok.get_vocab().values())), device=opt.devices[2])
    if opt.sweep:
        from probe_sweep import run

        return run(models, test, vocab, opt)
    pairs = []
    for i, r in enumerate(fit_rows):
        pos = positions(r, opt.positions)
        pairs.append([hidden(m, r, pos)[1].to(vocab.device) for m in (link, base)])
        if (i + 1) % 32 == 0:
            print("Fit", i + 1, flush=True)
    x, y = [torch.cat(z) for z in zip(*pairs)]
    print("Procrustes", tuple(x.shape), flush=True)
    if len(x) <= x.size(1):
        raise ValueError("Too few fit positions, increase --fit")
    fit = alignments(x, y)
    replacement = copy.deepcopy(blocks(base)[-1]).to(vocab.device)
    rows = []
    with (opt.out / "readout.jsonl").open("w") as f:
        for group, i, r in test:
            pos = positions(r, opt.positions)
            scores = evaluate(base, link, teacher, r, pos, vocab, fit, replacement)
            rows.append(
                dict(
                    group=group,
                    index=i,
                    id=r.get("id"),
                    positions=len(pos),
                    scores=scores,
                )
            )
            print(json.dumps(rows[-1], allow_nan=False), file=f, flush=True)
            if i % 16 == 0:
                print(group, i, flush=True)
    buf = io.StringIO()
    with redirect_stdout(buf):
        summary(rows)
    (opt.out / "summary.txt").write_text(buf.getvalue())
    print(buf.getvalue(), "Done", opt.out)


if __name__ == "__main__":
    main()
