"""White Conditional geometry on the original D50 DataDecide pair."""

from collections import Counter, deque
from contextlib import ExitStack
import random
from types import SimpleNamespace

import torch
import torch.distributed as dist
import link45
import d48
import link_v3
import link_v4
from probe_objectives import detach_input

OPTIONS = dict(center=256, bank=32, anchors=128, keys=1024, shrink=8.0, ridge=0.1)


def valid_rows(ids, mask):
    rows = link45.records(ids, mask)
    for row in rows:
        # link_v3.project indexes every ID after start, including any padding.
        row["ids"] = row["ids"][: row["positions"][-1] + 1]
    return rows


@torch.no_grad()
def fit(student, teacher, rows, seed, options=OPTIONS):
    opt = SimpleNamespace(**options)
    centers, bank = rows[: opt.center], rows[opt.center :]
    if len(bank) != opt.bank:
        raise ValueError("Incomplete White Conditional calibration")
    counts = Counter(t for r in centers for t in r["ids"][r["start"] :])
    keys = [t for t, _ in counts.most_common(opt.keys)]
    positions = [(i, j) for i, r in enumerate(bank) for j in range(len(r["positions"]))]
    indices = [[] for _ in bank]
    for i, j in random.Random(seed + 1).sample(positions, opt.anchors):
        indices[i].append(j)
    edges = list(range(len(student.model.layers) + 1))
    data = dict(
        version=link_v3.VERSION,
        edges=edges,
        keys=keys,
        anchors=opt.anchors,
        indices=indices,
        options=options,
    )
    for role, model in [("student", student), ("teacher", teacher)]:
        data[role] = link_v3.calibrate(
            model,
            centers,
            bank,
            dict(keys=keys, indices=indices),
            opt,
            edges,
            next(model.parameters()).device,
            opt.ridge,
        )
        if not all(torch.isfinite(t).all() for t in data[role].values()):
            raise ValueError(f"Nonfinite {role} calibration")
    return data


@torch.no_grad()
def prepare(student, teacher, windows, a, rank):
    from tokenizers import Tokenizer

    device = next(student.parameters()).device
    path = a.out / "white.pt"
    student.eval()
    if rank == 0:
        rows = []
        with torch.random.fork_rng(devices=[device.index]):
            torch.cuda.manual_seed(a.seed + 10000)
            for batch in windows.split(16):
                ids, mask = link45.rollout(
                    student, batch[:, : a.prefix].to(device, torch.long), a.response
                )
                rows.extend(valid_rows(ids, mask))
            torch.save(fit(student, teacher, rows, a.seed), path)
    dist.barrier()
    left, right = [link_v3.load(path, k, device) for k in ("student", "teacher")]
    tok = Tokenizer.from_file(str(a.root / "teacher/tokenizer.json"))
    special = {i for i, t in tok.get_added_tokens_decoder().items() if t.special}
    vocab = sorted(set(tok.get_vocab().values()) - special)
    print("White Conditional", a.white_geometry, left["digest"], flush=True)
    return White(student, left, right, vocab, version=a.white_geometry)


def curriculum(pred, terms, share):
    """Match the two gradient norms at each block's anchor projection."""
    var, cov = terms["geo_var"], terms["geo_cov"]
    if not share:
        return var, 0.0
    # Each loss uses its local valid-token mean. Account for the token
    # weighting in finish() before measuring the concatenated DDP norm.
    squares = []
    for term in (var, cov):
        g = torch.autograd.grad(term.sum(), pred, retain_graph=True)[0]
        squares.append(g.detach().square().sum((1, 2)))
    norms = torch.stack(squares) * pred.size(1) ** 2
    if dist.is_initialized():
        dist.all_reduce(norms)
    nv, nc = norms.sqrt().unbind()
    active = (nv > 0) & (nc > 0)
    weight = torch.where(active, share * nv / nc.clamp_min(1e-12), 0.0)
    return torch.where(active, 1 - share, 1.0) * var + weight * cov, weight.mean()


def next_share(history, baseline):
    if len(history) < 50 or not baseline:
        return 0.0
    ratio = sum(history) / len(history) / baseline
    return 0.75 * min(1.0, max(0.0, (0.90 - ratio) / 0.20))


def block_balance(layers, geometry, final, balanced):
    """Measure separate gradients of local sums after summing across ranks."""
    params = tuple(layers.parameters())

    def grad(term):
        grads = torch.autograd.grad(term, params, retain_graph=True)
        flat = torch.cat([g.detach().reshape(-1) for g in grads]).float()
        if dist.is_initialized():
            dist.all_reduce(flat)
        return flat

    g, f = grad(geometry), grad(final)
    ng, nf = g.norm(), f.norm()
    weight = torch.ones_like(ng)
    if balanced:
        weight = torch.where((ng > 0) & (nf > 0), nf / ng.clamp_min(1e-20), weight)
    return weight, dict(
        geometry_weight=weight,
        grad_share_geometry=weight * ng / (weight * ng + nf).clamp_min(1e-20),
        grad_cosine=torch.dot(g, f) / (ng * nf).clamp_min(1e-20),
        geometry_grad_sum_norm=ng,
        final_grad_sum_norm=nf,
    )


class White(link45.Link):
    def __init__(self, *args, version, **kwargs):
        super().__init__(*args, **kwargs)
        self.version = version
        self.history = deque(maxlen=50)
        self.baseline = None
        self.active_steps = 0
        self.first_active = None

    def record_var(self, extra, step):
        # Called on every rank after reduction, never during a forward replay.
        if extra["cov_weight"] > 0:
            self.active_steps += 1
            if self.first_active is None:
                self.first_active = step
        self.history.append(extra["geo_var"])
        if step == 20:
            self.baseline = sum(self.history) / len(self.history)
        if self.baseline:
            extra["initial_var_mean"] = self.baseline
        extra.update(
            var_mean=sum(self.history) / len(self.history),
            cov_active_steps=self.active_steps,
        )

    def forward(self, teacher, ids, mask, candidates, seed):
        rows = valid_rows(ids, mask)
        b, j = mask.nonzero(as_tuple=True)
        pos = j + rows[0]["start"]
        head = link45.endpoint_ids(rows, candidates[b, j], self.vocab, self.opts, seed)[
            "head"
        ]
        with torch.no_grad():
            ts, _, last, _ = link45.capture(teacher, rows, ids.device)
            target_norm = last[b, pos].float()
            target = link_v3.project(ts, rows, self.right)
        with ExitStack() as stack:
            if self.version == "v03":
                for layer in self.student.model.layers[1:]:
                    stack.callback(
                        layer.register_forward_pre_hook(
                            detach_input, with_kwargs=True
                        ).remove
                    )
            states, _, h, _ = link45.capture(self.student, rows, ids.device)
        pred = link_v3.project(states, rows, self.left)
        terms = link_v4.terms(pred, target)
        schedule = {}
        if self.version == "v04-var":
            loss = terms["geo_var"]
        elif self.version == "v04-cov":
            loss = terms["geo_cov"]
        elif self.version == "output":
            loss = pred.new_zeros(())
        elif self.version in ("v05", "v05-balanced"):
            share = next_share(self.history, self.baseline)
            loss, weight = curriculum(pred, terms, share)
            schedule = dict(
                secondary_target=pred.new_tensor(share),
                cov_weight=torch.as_tensor(weight, device=pred.device),
            )
        elif self.version == "v03":
            loss = terms["white_conditional_mse"]
        elif self.version == "v04":
            loss = terms["geo_corr"] + 0.1 * (terms["geo_var"] + terms["geo_cov"])
        else:
            raise ValueError(self.version)
        n = pos.numel()
        stats = {k: v.detach().mean() * n for k, v in terms.items()}
        norm = d48.distance(h[b, pos].float(), target_norm, (), 8)
        stats["final_norm_distance"] = norm.detach()
        geom = loss.mean() * n
        if self.version in ("v05", "v05-balanced"):
            weight, diagnostic = block_balance(
                self.student.model.layers, geom, norm, self.version == "v05-balanced"
            )
            geom = weight * geom
            schedule.update(diagnostic)
        objective, stats = self.finish(teacher, mask, geom, norm, stats, {"head": head})
        if "geometry_weight" in schedule:
            for name in ("geometry", "final"):
                schedule[name + "_grad_norm"] = (
                    schedule.pop(name + "_grad_sum_norm") / stats["response_tokens"]
                )
        stats.update(schedule)
        return objective, stats


def compare(out):
    import json
    from night48 import read, paired

    ref = out.parent / "channels-d50-a-20261230-162031"
    if not ref.is_dir():
        print("D50-A logs unavailable, skipping paired comparison")
        return
    a, b = [read(folder / "args.json") for folder in (out, ref)]
    if any(
        a[k] != b[k]
        for k in (
            "pair",
            "train_sha256",
            "dolma_eval_ids",
            "seed",
            "batch",
            "prefix",
            "response",
        )
    ):
        raise ValueError("D50-A comparison inputs differ")

    def final(folder):
        steps = [
            row["step"]
            for line in (folder / "metrics.jsonl").read_text().splitlines()
            if "dolma_nll" in (row := json.loads(line))
        ]
        values = (folder / "windows.jsonl").read_text().splitlines()
        if len(steps) != len(values):
            raise ValueError("Incomplete evaluation log")
        return json.loads(values[steps.index(200)])

    result = paired(final(out), final(ref))
    print("Dolma NLL minus D50-A at step 200", result, flush=True)
    (out / "vs_d50_a.json").write_text(json.dumps(result, allow_nan=False))
