"""Frozen full-width White Conditional adapter for local PP stages."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from geometry import identity, file_hash
from features import blocks

VERSION = "white-conditional-1"


def check_edges(edges, depth):
    if (
        len(edges) != depth + 1
        or edges[0] != 0
        or any(not isinstance(i, int) for i in edges)
        or any(a >= b for a, b in zip(edges, edges[1:]))
    ):
        raise ValueError("Invalid conditional boundaries")


@torch.no_grad()
def calibrate(model, centers, bank, reference_spec, opt, edges, work, ridge):
    from probe_v03 import reference
    from probe_whiten import prepare

    keys, indices = reference_spec["keys"], reference_spec["indices"]
    if len(blocks(model)) != edges[-1] or len(set(keys)) != len(keys):
        raise ValueError("Invalid calibration depth or token keys")
    ref = reference(model, centers, bank, keys, indices, opt)
    # D19 uses conditional endpoints for the token-wise term.
    plan = dict(pool0=edges, conditional=edges)
    mu, w, a = prepare(model, ref, centers, bank, indices, plan, work, ridge)[
        "conditional"
    ]
    sites = [2 * i for i in edges[1:]]
    return dict(
        mean=ref.mean[sites].cpu(),
        offset=ref.total[sites].cpu(),
        mu=mu.cpu(),
        white=w.cpu(),
        anchors=a.cpu(),
    )


def load(path, role, device, model_path=None, stage=None):
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if data["version"] != VERSION or role not in ("student", "teacher"):
        raise ValueError("Expected White Conditional adapter")
    if model_path and data["identity"][role] != identity(model_path):
        raise ValueError("Checkpoint mismatch")
    edges = data["edges"]
    n = len(edges) - 1
    check_edges(edges, n)
    start, end = stage or (0, n)
    if not 0 <= start < end <= n:
        raise ValueError("Invalid stage")
    keys = data["keys"]
    bank = data[role]
    d = bank["white"].size(-1)
    count = bank["anchors"].size(-1)
    shapes = dict(
        mean=(n, 1, d),
        mu=(n, 1, d),
        white=(n, d, d),
        offset=(n, len(keys) + 1, d),
        anchors=(n, d, count),
    )
    if (
        not count
        or count != data["anchors"]
        or any(bank[k].shape != shape for k, shape in shapes.items())
    ):
        raise ValueError("Malformed adapter")
    return dict(
        version=VERSION,
        digest=file_hash(path),
        depth=n,
        count=count,
        sites=[b - 1 for b in edges[start + 1 : end + 1]]
        if role == "teacher"
        else list(range(end - start)),
        keys={k: i for i, k in enumerate(keys)},
        **{k: bank[k][start:end].to(device) for k in shapes},
    )


def project(states, mb, link):
    keys = link["keys"]
    idx = torch.tensor(
        [keys.get(t, len(keys)) for r in mb for t in r["ids"][r["start"] :]],
        device=link["mean"].device,
    )
    result = []
    for j, i in enumerate(link["sites"]):
        x = states[i].float() - link["mean"][j]
        x = x - link["offset"][j].index_select(0, idx)
        x = (x - link["mu"][j]) @ link["white"][j]
        result.append(F.normalize(x, dim=-1) @ link["anchors"][j])
    return torch.stack(result)


def local_loss(states, mb, link, offset):
    pred = project(states, mb, link)
    target = torch.cat([r["z"][0, offset : offset + len(pred)] for r in mb], dim=1).to(
        pred.device
    )
    if pred.shape != target.shape:
        raise ValueError("Bad White Conditional target")
    return (pred - target).square().sum() / (link["depth"] * link["count"])


def main():
    from common import read_jsonl
    from probe_components import load as load_model
    from probe_v03 import select

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--d9", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--ridge", type=float, default=0.1)
    p.add_argument(
        "--devices",
        nargs=2,
        default=["cuda:1", "cuda:2"],
        metavar=("TEACHER", "STUDENT"),
    )
    p.add_argument("--work", default="cuda:3")
    args = p.parse_args()
    if args.out.exists() or not 0 < args.ridge < 1e6:
        p.error("Choose a new file and positive ridge")

    def read(name):
        return json.loads((args.d9 / name).read_text())

    settings = read("settings.json")
    opt = SimpleNamespace(**settings["options"])
    edges = read("plans.json")["conditional"]
    check_edges(edges, 16)
    spec = read("references.json")
    adapter = Path(opt.adapter)
    paths = json.loads((adapter / "manifest.json").read_text())["args"]
    groups = select(read_jsonl(adapter / "sequences.jsonl"), opt)
    for k, g in zip(("means", "anchors", "plan", "val"), groups):
        if [r["id"] for r in g] != settings["splits"][k]:
            raise ValueError("D9 split mismatch")
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(4)
    data = dict(
        version=VERSION,
        identity=settings["identity"],
        edges=edges,
        keys=spec["keys"],
        anchors=opt.anchors,
        ridge=args.ridge,
        shrink=opt.shrink,
        d9=str(args.d9),
    )
    for role, dev in zip(("teacher", "student"), args.devices):
        if identity(paths[role]) != data["identity"][role]:
            raise ValueError(role + " mismatch")
        model = load_model(paths[role], dev)
        plan = edges if role == "teacher" else list(range(len(edges)))
        data[role] = calibrate(
            model, *groups[:2], spec, opt, plan, args.work, args.ridge
        )
        del model
        if data[role]["anchors"].size(-1) != opt.anchors or not all(
            v.isfinite().all() for v in data[role].values()
        ):
            raise ValueError("Invalid calibration")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        torch.save(data, f)
    print("White Conditional", args.out, args.out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
