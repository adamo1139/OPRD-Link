"""Publish the Run15 256D calibration with derived diagnostics and no sequence data."""

import argparse
import json
import statistics
import tempfile
from pathlib import Path

import torch
from huggingface_hub import HfApi

from geometry import SIGNALS, load_link


def draw(plans, path):
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (1100, 980), "#0e1728")
    pen = ImageDraw.Draw(image)

    def font(size):
        try:
            return ImageFont.truetype("DejaVuSans.ttf", size)
        except OSError:
            return ImageFont.load_default()

    def label(x, y, text, size=17):
        pen.text(
            (x, y),
            text,
            fill="#ecf4ff",
            font=font(size),
        )

    def color(value):
        f = min(1, (value / 0.32) ** 0.5)
        return tuple(
            round(a + (b - a) * f) for a, b in zip((22, 38, 63), (97, 255, 207))
        )

    for k, (title, plan) in enumerate(
        zip(("Hidden states", "Residual changes"), plans)
    ):
        y = 94 + k * 446
        label(34, y - 80, title, 28)
        label(809, y - 72, "Teacher block (columns)")
        for j in (1, *range(5, 41, 5)):
            label(96 + (j - 1) * 24, y - 28, str(j))
        for i, row in enumerate(plan):
            top = y + i * 22
            label(40, top, f"S{i + 1:02}")
            for j, value in enumerate(row / row.sum()):
                x = 96 + j * 24
                pen.rectangle((x, top, x + 22, top + 20), fill=color(float(value)))
    label(35, 930, "Share of student block mass")
    for i, pct in enumerate((0, 1, 2, 4, 8, 16, 32)):
        x = 335 + 104 * i
        pen.rectangle((x, 930, x + 34, 951), fill=color(pct / 100))
        label(x + 42, 930, f"{pct}%")
    image.save(path)


def prepare(src, out, repo):
    manifest = json.loads((src / "manifest.json").read_text())
    report = json.loads((src / "report.json").read_text())
    args = manifest["args"]
    settings = dict(
        count=4096,
        dim=256,
        channel=8,
        positions=64,
        epsilon=0.05,
        gap_weight=1.0,
        max_new_tokens=256,
        temperature=1.0,
        samples=1,
    )
    if any(args[k] != v for k, v in settings.items()):
        raise ValueError("Expected full Run15 256D calibration settings")
    path = src / "link.pt"
    link = load_link(path, "student", "cpu")
    load_link(path, "teacher", "cpu")
    if (
        torch.load(path, weights_only=True, map_location="cpu")["identity"]
        != manifest["identity"]
    ):
        raise ValueError("Manifest checkpoint hashes differ from adapter")
    public = {k: manifest[k] for k in ("fit_tokens", "val_tokens", "torch", "identity")}
    public.update(args=settings, sha256=link["digest"])
    (out / "manifest.json").write_text(json.dumps(public, indent=2))
    (out / "report.json").write_bytes((src / "report.json").read_bytes())
    (out / "link.pt").symlink_to(path.resolve())
    values = dict(repo=repo, overlap=f"{100 * report['plan_overlap']:.2f}")
    for key in ("fit_tokens", "val_tokens"):
        values[key] = f"{manifest[key]:,}"
    plans = []
    for q in SIGNALS:
        r = report[q]
        plan = torch.tensor(r["plan"])
        if (
            plan.shape != (16, 40)
            or not torch.equal(plan, link[q]["plan"])
            or link[q]["rotation"].size(-1) != 256
        ):
            raise ValueError("Wrong adapter or report")
        plans.append(plan)
        for key in ("fit_cos", "cos", "shifted"):
            values[f"{q}_{key}"] = f"{torch.tensor(r[key]).mean():.5f}"
        values[q + "_weighted_cos"] = f"{r['weighted_cos']:.5f}"
        values[q + "_links"] = f"{statistics.mean(r['effective_links_per_row']):.2f}"
    draw(plans, out / "transport.png")
    card = Path(__file__).with_name("adapter_card.md").read_text()
    for key, value in values.items():
        card = card.replace(f"@{key}@", value)
    if "@" in card:
        raise ValueError("Incomplete card")
    (out / "README.md").write_text(card)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("--repo", default="RockTheBoat/OPRD-Link-Poziomka-Run15-256D")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        prepare(args.adapter, out, args.repo)
        print((out / "README.md").read_text())
        if args.publish:
            api = HfApi()
            api.create_repo(args.repo, private=False, exist_ok=True)
            if api.model_info(args.repo).private:
                raise RuntimeError("Target repo is private")
            commit = api.upload_folder(
                repo_id=args.repo,
                folder_path=tmp,
                commit_message="Publish Run15 OPRD-Link 256D calibration",
            )
            info = api.model_info(args.repo, revision=commit.oid, files_metadata=True)
            artifact = next(f for f in info.siblings if f.rfilename == "link.pt")
            if (
                artifact.lfs.sha256
                != json.loads((out / "manifest.json").read_text())["sha256"]
            ):
                raise RuntimeError("Uploaded adapter checksum mismatch")
            print("Verified", commit.commit_url)


if __name__ == "__main__":
    main()
