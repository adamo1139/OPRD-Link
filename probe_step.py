"""D15. CPU FP32 accumulation and one reversible fresh AdamW update."""

from contextlib import contextmanager, ExitStack
import torch
from probe_objectives import teacher_data, losses, tokens
from probe_spectrum import OOD


@contextmanager
def virtual_step(model, backward, lr, observe=None):
    params = [p for k, p in model.named_parameters() if ".mlp.gate.weight" not in k]
    if any(p.requires_grad or p.grad is not None for p in params):
        raise ValueError("Expected frozen model")
    grads = {}

    def collect(p):
        if p not in grads:
            grads[p] = torch.zeros_like(p, device="cpu", dtype=torch.float32)
        grads[p].add_(p.grad.cpu())
        p.grad = None

    with ExitStack() as stack:
        for p in params:
            p.requires_grad_(True)
            stack.callback(p.requires_grad_, False)
            stack.callback(setattr, p, "grad", None)
            stack.callback(p.register_post_accumulate_grad_hook(collect).remove)
        backward()
    norm = torch.stack([g.norm() for g in grads.values()]).norm()
    if not norm.isfinite() or not norm:
        raise FloatingPointError("Invalid gradient")
    factor = min(1.0, 1 / (float(norm) + 1e-6))
    original = {}
    changed = count = 0
    try:
        with torch.no_grad():
            for p, g in grads.items():
                old = original[p] = p.detach().to("cpu", copy=True)
                g.mul_(factor)
                master = old.float().clone().addcdiv_(g, g.abs().add_(1e-8), value=-lr)
                new = master.to(p.dtype)
                if observe is not None:
                    observe(p, g, old, master, new)
                changed += int((new != old).sum())
                count += p.numel()
                p.copy_(new)
        yield dict(
            norm=float(norm),
            clip=factor,
            changed_pct=100 * changed / count,
            parameters=count,
        )
    finally:
        with torch.no_grad():
            for p, old in original.items():
                p.copy_(old)
            if any(not torch.equal(p.cpu(), old) for p, old in original.items()):
                raise RuntimeError("Restore failed")


@torch.no_grad()
def score(models, refs, vocabs, edges, tests):
    result = {}
    for domain, rows in tests.items():
        values = []
        for r in rows:
            data = teacher_data(models, refs, vocabs, r, edges, OOD)
            obj = losses(models[0], refs[0], vocabs[0], r, data, OOD)
            values.append([float(obj[k]) / len(tokens(r)) for k in OOD])
        result[domain] = values
    return result


def paired_delta(base, after):
    out = {}
    rng = torch.Generator().manual_seed(123)
    for d, values in after.items():
        delta = torch.tensor(values, dtype=torch.double) - torch.tensor(
            base[d], dtype=torch.double
        )
        if not delta.isfinite().all():
            raise FloatingPointError(d)
        idx = torch.randint(len(delta), (2000, len(delta)), generator=rng)
        ci = delta[idx].mean(1).quantile(delta.new_tensor([0.025, 0.975]), dim=0)
        out[d] = {
            k: [float(delta[:, j].mean()), *ci[:, j].tolist()]
            for j, k in enumerate(OOD)
        }
    return out


def step(models, refs, vocabs, edges, rows, tests, base, terms, lr):
    n = sum(len(tokens(r)) for r in rows)

    def backward():
        for r in rows:
            names = [k.split("@")[0] for k in terms]
            data = teacher_data(models, refs, vocabs, r, edges, names)
            for key, weight in terms.items():
                label, _, window = key.partition("@")
                loss = losses(
                    models[0], refs[0], vocabs[0], r, data, [label], int(window or 0)
                )[label]
                (loss * (weight / n)).backward()
                del loss

    with virtual_step(models[0], backward, lr) as info:
        after = score(models, refs, vocabs, edges, tests)
    return dict(**info, terms=terms, scores=after, delta=paired_delta(base, after))
