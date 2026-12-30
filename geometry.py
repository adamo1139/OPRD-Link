"""Frozen Link geometry. Row vectors, zero-based decoder blocks."""

import hashlib
from pathlib import Path
import torch
import torch.nn.functional as F

SIGNALS = ("hidden", "delta")
VERSION = "oprd-link-1"


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def identity(path):
    root = Path(path)
    files = sorted(root.glob("*.safetensors"))
    if not files:
        raise ValueError(f"No safetensors in {root}")
    return {f.name: file_hash(f) for f in [root / "config.json", root / "tokenizer.json", *files]}


def sinkhorn(cost, epsilon, tol=1e-7):
    """Balanced log-domain transport, including unequal layer counts."""
    if epsilon <= 0 or not torch.isfinite(cost).all():
        raise ValueError("Invalid transport cost or temperature")
    k = -cost.double().cpu() / epsilon
    m, n = k.shape
    v = torch.zeros(n, dtype=k.dtype)
    for it in range(5000):
        u = -(k + v).logsumexp(1)
        v = -(k + u[:, None]).logsumexp(0)
        if it % 10 == 0:
            plan = (k + u[:, None] + v).exp() / n
            if (plan.sum(1) - 1 / m).abs().max() < tol:
                return plan.float()
    # Nearly diagonal kernels can stall under alternating normalization.
    # Refine the same dual at fixed epsilon. Column normalization is exact
    # by construction. The remaining gradient is the row marginal error.
    print("Sinkhorn: refining dual at fixed epsilon", epsilon, flush=True)
    eye = torch.eye(m, dtype=k.dtype)
    for _ in range(100):
        plan = (k + u[:, None]).softmax(0) / n
        rows = plan.sum(1)
        grad = rows - 1 / m
        if grad.abs().max() < tol and (plan.sum(0) - 1 / n).abs().max() < tol:
            return plan.float()
        # The dual has a constant shift freedom. Damping only affects the
        # search direction, never the kernel or the convergence test.
        hessian = torch.diag(rows) - n * (plan @ plan.T)
        direction = torch.linalg.solve(hessian + 1e-12 * eye, grad)
        direction -= direction.mean()
        step = min(1.0, 10.0 / max(1.0, direction.abs().max().item()))
        log_probs = (k + u[:, None]).log_softmax(0)
        for _ in range(32):
            trial = u - step * direction
            delta = (log_probs - step * direction[:, None]).logsumexp(0).mean() + step * direction.mean()
            if delta <= -1e-4 * step * grad.dot(direction):
                u = trial
                break
            step *= 0.5
        else:
            break
    raise ValueError(f"Transport failed at epsilon={epsilon}, max row error={grad.abs().max().item():.3g}")


def procrustes(cross, energy_s, energy_t):
    # cross = sum S.T @ T. One scale per edge, independent of rotation.
    if min(float(energy_s.min()), float(energy_t.min())) <= 0:
        raise ValueError("Degenerate activation energy")
    u, _, vh = torch.linalg.svd(cross, full_matrices=False)
    return u @ vh, (energy_s[:, None] / energy_t).sqrt()


def permutations(affinity, energy, group):
    """Greedy balanced groups. Process all teacher candidates for one student in parallel."""
    import numpy as np

    a = affinity.cpu().numpy()
    e = energy.cpu().numpy()
    n, d = e.shape
    if group < 1 or d % group:
        raise ValueError("channel size must divide projection dimension")
    rows = np.arange(n)
    used = np.zeros_like(a)
    out = []
    for mode in range(4):
        taken = np.zeros_like(e, dtype=bool)
        perm = np.empty((n, d), dtype=np.int64)
        for start in range(0, d, group):
            score = np.zeros_like(e)
            hits = np.zeros_like(e)
            total = np.zeros(n)
            for k in range(group):
                if not k:
                    key = e
                elif mode == 0:
                    key = score
                elif mode == 1:
                    key = -score
                elif mode == 2:
                    key = -np.abs(e - (group * e.mean(1) - total)[:, None] / (group - k))
                else:
                    key = -hits + 0.01 * score / group
                idx = np.where(taken, -np.inf, key).argmax(1)
                perm[:, start + k] = idx
                taken[rows, idx] = True
                total += e[rows, idx]
                score += a[rows, idx]
                hits += used[rows, idx]
            ids = perm[:, start : start + group]
            used[rows[:, None, None], ids[:, :, None], ids[:, None, :]] += 1
        out.append(torch.from_numpy(perm))
    return torch.stack(out, dim=1)


def load_link(path, role, device, model_path=None, *, components=False, include_delta=False):
    data = torch.load(path, weights_only=True, map_location="cpu")
    expected = "component-probe-1" if components else VERSION
    if data["version"] != expected or role not in ("student", "teacher"):
        raise ValueError("Incompatible Link format")
    if model_path and data["identity"][role] != identity(model_path):
        raise ValueError(f"{role} checkpoint does not match Link")
    result = {"channel": data["channel"], "digest": file_hash(path)}
    if components:
        result["signals"] = ("hidden", "delta", "attention", "ffn") if include_delta else ("hidden", "attention", "ffn")
    for q in result.get("signals", SIGNALS):
        edge = data[q]
        m, n = edge["plan"].shape
        d = edge["student"]["basis"].shape[-1]
        if d % data["channel"] or edge["rotation"].shape != (m, n, d, d) or edge["scale"].shape != (m, n):
            raise ValueError("Invalid Link dimensions")
        plan = edge["plan"]
        if (
            (plan < 0).any()
            or (edge["scale"] <= 0).any()
            or any(
                (plan.sum(axis) - target).abs().max() > 1e-5 for axis, target in [(0, 1 / n), (1, 1 / m)]
            )
        ):
            raise ValueError("Invalid plan or scale")
        p = edge["perm"]
        if p.shape != (m, n, 4, d) or not (p.sort().values == torch.arange(d)).all():
            raise ValueError("Invalid permutation")
        tensors = dict(edge[role])
        if role == "student":
            tensors.update({k: edge[k] for k in ("rotation", "scale", "plan", "perm")})
        if any(not t.isfinite().all() for t in tensors.values()):
            raise ValueError("Non-finite adapter")
        result[q] = {k: t.to(device) for k, t in tensors.items()}
    return result


def project(x, basis, i):
    return (x.float() - basis["mean"][i]) @ basis["basis"][i]


def edge_terms(x, y, perm, channel):
    """[edges,tokens,d] -> three sums over tokens per edge."""

    def distance(a, b):
        return 1 - F.cosine_similarity(a, b, dim=-1, eps=1e-6)

    angular = distance(x, y).sum(1)
    norm = ((x.norm(dim=-1) + 1e-6).log() - (y.norm(dim=-1) + 1e-6).log()).square().sum(1)
    local = 0
    for p in perm.unbind(1):
        idx = p[:, None, :].expand_as(y)
        a = x.gather(2, idx).unflatten(-1, (-1, channel))
        b = y.gather(2, idx).unflatten(-1, (-1, channel))
        local = local + distance(a, b).mean(-1).sum(1)
    return torch.stack((angular, local / perm.shape[1], norm), 1)


def layer_loss(z, targets, edge, i, channel, chunk, norm_weight):
    """First-order VJP at the small projection boundary. Free each edge graph immediately."""
    sums = z.new_zeros(3)
    grad = torch.zeros_like(z) if z.requires_grad else None
    leaf = z.detach().requires_grad_(grad is not None)
    for j in range(0, targets.size(0), chunk):
        sl = slice(j, j + chunk)
        y = torch.bmm(targets[sl].float(), edge["rotation"][i, sl].transpose(1, 2))
        y = y * edge["scale"][i, sl, None, None]
        terms = edge_terms(leaf.expand_as(y), y, edge["perm"][i, sl], channel)
        values = edge["plan"][i, sl] @ terms
        sums += values.detach()
        if grad is not None:
            part = values[0] + values[1] + norm_weight * values[2]
            grad += torch.autograd.grad(part, leaf)[0]
    loss = sums[0] + sums[1] + norm_weight * sums[2]
    if grad is not None:
        loss = loss + ((z - z.detach()) * grad).sum()
    return loss, sums
