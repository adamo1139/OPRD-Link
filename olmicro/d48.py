"""Same-coordinate late-checkpoint losses. All use corresponding blocks."""

import torch
import torch.nn.functional as F
import link45
from features import feature
from geometry import project

from night48 import MODES

SIGNALS = ("hidden", "attention", "ffn")


ABLATIONS = (
    "hidden",
    "attention",
    "ffn",
    "delta",
    "global",
    "local",
    "procrustes",
    "random",
)


PCA_ABLATIONS = ("center", "uncentered", "orthogonal", "wide512", "wide1024")

HIDDEN_ABLATIONS = (
    "native-contiguous",
    "native-random-local",
    "native-random",
    "pca-random",
    "pca-local",
)


def native_groups(width, depth, seed, device):
    rng = torch.Generator().manual_seed(seed)
    return (
        torch.stack([torch.randperm(width, generator=rng) for _ in range(depth * 4)])
        .view(depth, 4, width)
        .to(device)
    )


def random_groups(left, seed, signals=SIGNALS):
    # One fixed draw per signal, layer and grouping. Leave rollout RNG alone.
    rng = torch.Generator().manual_seed(seed)
    for key in signals:
        perm = left[key]["perm"]
        for i in range(len(perm)):
            perm[i, i].copy_(
                torch.stack(
                    [torch.randperm(perm.size(-1), generator=rng) for _ in perm[i, i]]
                )
            )


def distance(x, y, perms, channel, *, local_only=False):
    # Squared normalized difference stays exactly zero on identical vectors,
    # including zero vectors. Keep only the first-order VJP during training.
    def angular(a, b):
        return 0.5 * (
            F.normalize(a, dim=-1, eps=1e-6) - F.normalize(b, dim=-1, eps=1e-6)
        ).square().sum(-1)

    loss = (
        angular(x, y)
        + 0.1 * ((x.norm(dim=-1) + 1e-6).log() - (y.norm(dim=-1) + 1e-6).log()).square()
    )
    if local_only:
        loss = 0.0
    for p in perms:
        a, b = [v.index_select(-1, p).unflatten(-1, (-1, channel)) for v in (x, y)]
        loss = loss + angular(a, b).mean(-1) / len(perms)
    return loss.sum()


def geometry(mode, states, aux, ts, ta, left, right, *, audit=False, ablation=None):
    depth = len(states) - 1
    total = states[0].new_zeros((), dtype=torch.float32)
    stats = {}
    if mode == "control":
        return total, stats
    if mode not in MODES:
        raise ValueError(mode)
    if ablation and (
        mode != "channels"
        or ablation not in ABLATIONS + HIDDEN_ABLATIONS + PCA_ABLATIONS
    ):
        raise ValueError(ablation)
    keys = (
        ("delta",)
        if mode == "delta"
        else ((ablation,) if ablation in (*SIGNALS, "delta") else SIGNALS)
    )
    if ablation in HIDDEN_ABLATIONS + PCA_ABLATIONS:
        keys = ("hidden",)
    local_only = ablation in (
        "local",
        "native-contiguous",
        "native-random-local",
        "pca-local",
    )
    for key in keys:
        value = 0.0
        for i in range(depth):
            x, y = feature(states, i, key, aux), feature(ts, i, key, ta)
            perms = ()
            if "feature_match" in left:
                match = left["feature_match"]
                x = ((x.float() - match["sm"][i]) @ match["sb"][i]) * match["sign"][i]
                y = (y.float() - match["tm"][i]) @ match["tb"][i]
                perms = (
                    left["pca_groups"][i]
                    if "pca_groups" in left
                    else left[key]["perm"][i, i]
                )
            elif ablation in PCA_ABLATIONS:
                if ablation == "center":
                    x, y = [v - right[key]["mean"][i] for v in (x, y)]
                else:
                    x, y = [project(v, right[key], i) for v in (x, y)]
                perms = left["pca_groups"][i]
            elif ablation and ablation.startswith("native-"):
                if x.shape != y.shape or x.size(-1) % left["channel"]:
                    raise ValueError(
                        "Native controls require equal, group-divisible widths"
                    )
                perms = (
                    (torch.arange(x.size(-1), device=x.device),)
                    if ablation == "native-contiguous"
                    else left["native_groups"][i]
                )
            elif mode in ("pca", "channels"):
                if ablation == "procrustes":
                    # Compare in the student PCA coordinates used to fit groups.
                    x = project(x, left[key], i)
                    y = project(y, right[key], i) @ left[key]["rotation"][i, i].T
                else:
                    x, y = [project(v, right[key], i) for v in (x, y)]
                if mode == "channels" and ablation != "global":
                    perms = left[key]["perm"][i, i]
            elif mode == "delta":
                perms = (torch.arange(x.size(-1), device=x.device),)
            if x.requires_grad:
                leaf = x.detach().requires_grad_()
                part = distance(leaf, y, perms, left["channel"], local_only=local_only)
                g = torch.autograd.grad(part, leaf)[0]
                value = value + part.detach() + ((x - x.detach()) * g).sum()
            else:
                value = value + distance(
                    x, y, perms, left["channel"], local_only=local_only
                )
        stats[key + "_distance"] = (value if audit else value.detach()) / depth
        total = total + value / depth
    return total / len(keys), stats


def prepare(student, root, path, mode, weight, *, d50_a=False, ablation=None, seed=221):
    from tokenizers import Tokenizer

    device = next(student.parameters()).device
    tok = Tokenizer.from_file(str(root / "teacher/tokenizer.json"))
    special = {i for i, t in tok.get_added_tokens_decoder().items() if t.special}
    vocab = sorted(set(tok.get_vocab().values()) - special)
    left = link45.load_link(
        path, "student", device, components=True, include_delta=ablation == "delta"
    )
    right = link45.load_link(
        path, "teacher", device, components=True, include_delta=ablation == "delta"
    )
    if ablation in ("native-random", "native-random-local"):
        left["native_groups"] = native_groups(
            student.config.hidden_size, len(student.model.layers), seed, device
        )
    if ablation in ("random", "pca-random"):
        random_groups(left, seed, ("hidden",) if ablation == "pca-random" else SIGNALS)
    return link45.Link(
        student,
        left,
        right,
        vocab,
        d48_mode=mode,
        d48_weight=weight,
        d50_a=d50_a,
        ablation=ablation,
    )
