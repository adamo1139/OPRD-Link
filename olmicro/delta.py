"""D42/D43 linear CKA on unnormalized block boundaries."""

import json
import torch
from torch.utils.checkpoint import checkpoint
from flexkd import reverse_kl
from prepare import PAIR

DEPTH = 15
SPANS = [(i, i + k) for k in (1, 2, 3, 5) for i in range(DEPTH - k + 1)]
TEMP = 0.05


def trace(model, ids):
    # Include the actual first block input (after embedding normalization).
    points = []

    def capture(layer, args, out):
        if not points:
            points.append(args[0])
        points.append(out)

    hooks = [layer.register_forward_hook(capture) for layer in model.model.layers]
    try:
        last = model.model(ids, use_cache=False).last_hidden_state
    finally:
        for hook in hooks:
            hook.remove()
    if len(points) != len(model.model.layers) + 1:
        raise RuntimeError("Missing residual boundaries")
    return [h.flatten(0, 1) for h in points], last.flatten(0, 1)


def gram(x):
    x = x.float()
    x = x - x.mean(0)
    k = (x @ x.T).flatten()
    return k / k.norm().clamp_min(1e-12)


def delta_grams(points):
    return torch.stack(
        [gram(b.float() - a.float()) for a, b in zip(points, points[1:])]
    )


def weights(cka):
    return torch.softmax(cka / TEMP, dim=-1)


def mapping(path, sha, seed, sequences):
    data = json.loads(path.read_text())
    w = torch.tensor(data["weights"], dtype=torch.float32)
    matrix = torch.tensor(data["fit"]["delta"])[:DEPTH, :DEPTH]
    if not (
        data["pair"] == PAIR
        and data["sha256"] == sha
        and data["seed"] == seed
        and data["sequences"] == sequences
        and w.shape == (DEPTH, DEPTH)
        and torch.isfinite(w).all()
        and (w >= 0).all()
        and torch.allclose(w, weights(matrix), atol=1e-6)
    ):
        raise ValueError("Invalid or incompatible D42 mapping")
    return w


class DeltaKD(torch.nn.Module):
    def __init__(self, student, w):
        super().__init__()
        self.student = student
        self.register_buffer("alignment", w)

    def forward(self, windows, teacher):
        ids = windows[:, :-1].contiguous()
        with torch.no_grad():
            tp, t = trace(teacher, ids)
            target = self.alignment @ delta_grams(tp)
            del tp
        sp, s = trace(self.student, ids)

        # Recompute one student Gram at a time during backward.
        def distance(a, b, ref):
            return 1 - gram(b.float() - a.float()).dot(ref)

        loss = torch.stack(
            [
                checkpoint(
                    distance, a, b, r, use_reentrant=False, preserve_rng_state=False
                )
                for a, b, r in zip(sp[:-1], sp[1:], target, strict=True)
            ]
        ).mean()
        kl = sum(
            checkpoint(
                reverse_kl,
                self.student.lm_head,
                teacher.lm_head,
                x,
                y,
                use_reentrant=False,
                preserve_rng_state=False,
            )
            for x, y in zip(s.split(128), t.split(128), strict=True)
        ) / len(s)
        return loss, kl
