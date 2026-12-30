"""Two forward passes on frozen models. Bounded statistics, no hidden-state cache."""

import torch
import torch.nn.functional as F
from features import blocks, capture, feature, microbatches
from geometry import SIGNALS, VERSION, project, procrustes, permutations, sinkhorn


class Covariance:
    def __init__(self, layers, width, device):
        self.n = 0
        self.mean = torch.zeros(layers, width, device=device)
        self.m2 = torch.zeros(layers, width, width, device=device)

    def update(self, states, q, aux=None):
        # Merge centred batches instead of subtracting two large raw moments.
        for i in range(len(self.mean)):
            x = feature(states, i, q, aux).to(self.mean.device)
            n = len(x)
            mu = x.mean(0)
            diff = mu - self.mean[i]
            centered = x - mu
            self.m2[i].addmm_(centered.T, centered)
            self.m2[i].addr_(diff, diff, alpha=self.n * n / (self.n + n))
            self.mean[i].add_(diff, alpha=n / (self.n + n))
        self.n += n

    def finish(self, d, device):
        if self.n <= d or self.mean.size(1) < d:
            raise ValueError("PCA needs more fit tokens than dimensions and d <= model width")
        basis, evr = [], []
        for mat in self.m2:
            val, vec = torch.linalg.eigh(mat.to(device))
            if val[-d] <= 0:
                raise ValueError("Rank deficient PCA, reduce --dim")
            basis.append(vec[:, -d:].flip(1).cpu())
            evr.append(float(val[-d:].sum() / val.sum()))
        return dict(mean=self.mean.cpu(), basis=torch.stack(basis)), evr


def weight_signature(layer, basis):
    """Read/write structure in PCA coordinates, including packed expert weights."""
    d = basis.size(1)
    sig = basis.new_zeros(d, d)
    names = []
    for name, p in layer.named_parameters():
        if p.ndim not in (2, 3):
            continue
        write = name.endswith(("down_proj.weight", "dense.weight", "o_proj.weight", "fused_experts.down"))
        w = p.transpose(-1, -2) if write else p
        if w.size(-1) != basis.size(0):
            continue
        v = w.float() @ basis
        v = v.reshape(-1, d)
        gram = v.T @ v
        sig += gram / gram.trace().clamp_min(1e-12)
        names.append(name)
    return sig, names


def normalize(m):
    return m / m.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None].clamp_min(1e-12)


class Side:
    def __init__(self, model, device, bs, dim, signals=SIGNALS):
        self.signals = signals
        self.extra = any(q not in SIGNALS for q in signals)
        self.model = model
        self.device = device
        self.bs = bs
        self.dim = dim
        self.layers = blocks(model)

    def prepare(self, fit, budget):
        moments = {
            q: Covariance(len(self.layers), self.model.config.hidden_size, self.bs if self.extra else self.device) for q in self.signals
        }
        for step, batch in enumerate(microbatches(fit, budget, 32)):
            if step % 100 == 0:
                print("Covariance batches", step, flush=True)
            states, aux, *_ = capture(self.model, batch, self.device, extras=self.extra)
            for q in self.signals:
                moments[q].update(states, q, aux)
        projections = {q: moments.pop(q).finish(self.dim, self.bs) for q in self.signals}
        self.install(projections)

    def install(self, projections):
        self.pca = {}
        self.evr = {}
        self.weights = {}
        self.activity = {}
        self.sources = []
        self.routes = {}
        for q in self.signals:
            pca, self.evr[q] = projections[q]
            self.pca[q] = {k: v.to(self.device) for k, v in pca.items()}
            sig = []
            for i, layer in enumerate(self.layers):
                w, names = weight_signature(layer, self.pca[q]["basis"][i])
                if q == SIGNALS[0]:
                    self.sources.append({"weights": names, "activations": []})
                sig.append(w)
            self.weights[q] = torch.stack(sig)
            self.activity[q] = {}

    def encode(self, batch, fit):
        states, aux, _, _ = capture(self.model, batch, self.device, extras=fit or self.extra)
        result = {}
        for q in self.signals:
            zs = []
            for i, a in enumerate(aux):
                z = project(feature(states, i, q, aux), self.pca[q], i)
                zs.append(z)
                if not fit:
                    continue
                if q == SIGNALS[0]:
                    self.sources[i]["activations"] = sorted(a)
                    if "routing" in a:
                        self.routes[i] = self.routes.get(i, 0) + a["routing"].sum(0)
                # Cross moments with both signals, internal module outputs and gate usage.
                for name, x in [(k, feature(states, i, k)) for k in SIGNALS] + list(a.items()):
                    if name == "routing":
                        v = x.float()
                    else:
                        v = x.float() @ self.pca[q]["basis"][i]
                    key = (i, name)
                    if key not in self.activity[q]:
                        self.activity[q][key] = v.new_zeros(self.dim, v.size(1))
                    self.activity[q][key].addmm_(z.T, v)
            result[q] = torch.stack(zs).to(self.bs)
        return result

    def signatures(self, q):
        act = torch.zeros_like(self.weights[q])
        for (i, _), v in self.activity[q].items():
            act[i] += normalize(v @ v.T)
        return normalize(act).to(self.bs), normalize(self.weights[q]).to(self.bs)

    def report(self):
        return dict(
            evr=self.evr, sources=self.sources, route_mass={i: v.tolist() for i, v in self.routes.items()}
        )


def agreement(x, y, r):
    # [student, teacher] means across matched token positions
    return torch.stack(
        [
            (F.normalize(x[i], dim=-1) * F.normalize(y @ rot.mT, dim=-1)).sum(-1).mean(-1)
            for i, rot in enumerate(r)
        ]
    )


def affinity(m):
    m = m.abs()
    return m / m.mean((-1, -2), keepdim=True).clamp_min(1e-10)


@torch.no_grad()
def calibrate(student, teacher, fit, val, identity, args, *, signals=SIGNALS, paired=False):
    d = args.dim
    if not fit or not val or d < 1 or args.channel < 1 or d % args.channel:
        raise ValueError("Need fit/validation and dim divisible by channel")
    work = args.work_device
    sides = [
        Side(model, dev, work, d, signals)
        for model, dev in [(student, args.student_device), (teacher, args.teacher_device)]
    ]
    s, t = sides
    m, n = len(s.layers), len(t.layers)
    if paired:
        from paired_basis import prepare_pair

        prepare_pair(s, t, fit, args.batch_tokens)
    else:
        for name, side in zip(("student", "teacher"), sides):
            print("PCA + weight signatures", name, flush=True)
            side.prepare(fit, args.batch_tokens)
    cross = {q: torch.zeros(m * d, n * d, device=work) for q in signals}
    energy = {q: [torch.zeros(depth, d, device=work) for depth in (m, n)] for q in signals}

    def pairs(rows, train):
        for mb in microbatches(rows, args.batch_tokens, 32):
            yield s.encode(mb, train), t.encode(mb, train)

    print("Matched projections and activation signatures", flush=True)
    fit_cos = {q: torch.zeros(m * d, n * d, device=work) for q in signals}
    fit_count = 0
    for step, (xs, ys) in enumerate(pairs(fit, True)):
        if step % 100 == 0:
            print("Projected batches", step, flush=True)
        fit_count += xs["hidden"].size(1)
        for q in signals:
            x, y = xs[q], ys[q]
            cross[q].addmm_(x.transpose(1, 2).reshape(m * d, -1), y.transpose(1, 2).reshape(n * d, -1).T)
            fit_cos[q].addmm_(
                F.normalize(x, dim=-1).transpose(1, 2).reshape(m * d, -1),
                F.normalize(y, dim=-1).transpose(1, 2).reshape(n * d, -1).T,
            )
            energy[q][0] += x.square().sum(1)
            energy[q][1] += y.square().sum(1)
    link = dict(version=VERSION if signals == SIGNALS else "component-probe-1", identity=identity, channel=args.channel)
    report = {"student": s.report(), "teacher": t.report()}
    rotations = {}
    for q in signals:
        print("Procrustes + permutations", q, flush=True)
        mat = cross.pop(q).view(m, d, n, d).transpose(1, 2)
        es, et = energy[q]
        # Bound SVD workspace and affinity computation to one row of edges.
        r = torch.stack([procrustes(row, es[i : i + 1].sum(1), et.sum(1))[0] for i, row in enumerate(mat)])
        scale = (es.sum(1)[:, None] / et.sum(1)).sqrt()
        fit_cos[q] = (fit_cos[q].view(m, d, n, d).transpose(1, 2) * r).sum((-2, -1)) / fit_count
        rotations[q] = r
        ss, tt = s.signatures(q), t.signatures(q)
        perms = []
        for i, rot in enumerate(r):
            sim = sum(affinity(a[i]) + affinity(rot @ b @ rot.mT) for a, b in zip(ss, tt))
            perms.append(
                permutations(
                    sim,
                    es[i] + scale[i, :, None].square() * (rot.square() @ et.unsqueeze(-1)).squeeze(-1),
                    args.channel,
                )
            )
        link[q] = dict(
            rotation=r.cpu(),
            scale=scale.cpu(),
            perm=torch.stack(perms),
            student={k: v.cpu() for k, v in s.pca[q].items()},
            teacher={k: v.cpu() for k, v in t.pca[q].items()},
        )
    print("Held-out agreement and transport", flush=True)
    stats = {q: torch.zeros(3, m, n, device=work) for q in signals}
    count = 0
    for xs, ys in pairs(val, False):
        size = xs["hidden"].size(1)
        for q in signals:
            a = agreement(xs[q], ys[q], rotations[q])
            control = agreement(xs[q], ys[q].roll(max(1, size // 2), 1), rotations[q])
            stats[q] += torch.stack([a, control, a.square()]) * size
        count += size
    for q in signals:
        cos, null, sq = stats[q] / count
        std = (sq - cos.square()).clamp_min(0).sqrt()
        reliable = (cos - null - std).clamp_min(0)
        gap = reliable * (1 - cos).clamp_min(0)
        cost = 1 - cos - args.gap_weight * gap
        print(f"Transport {q}: epsilon={args.epsilon}, cost range [{cost.min():.5g}, {cost.max():.5g}]", flush=True)
        plan = sinkhorn(cost, args.epsilon)
        link[q]["plan"] = plan
        report[q] = dict(
            fit_cos=fit_cos[q].tolist(),
            cos=cos.tolist(),
            shifted=null.tolist(),
            batch_std=std.tolist(),
            gap=gap.tolist(),
            cost=cost.tolist(),
            plan=plan.tolist(),
            weighted_cos=float((cos.cpu() * plan).sum()),
            effective_links_per_row=torch.special.entr(plan * m).sum(1).exp().tolist(),
        )
    if paired:
        link["projection"] = report["projection"] = "paired-cross-svd"
    if "delta" in signals:
        report["plan_overlap"] = float(torch.minimum(link["hidden"]["plan"], link["delta"]["plan"]).sum())
    return link, report
