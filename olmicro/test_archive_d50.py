import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import archive_d50 as a
from prepare import digest


class ArchiveTest(unittest.TestCase):
    def test_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "datadecide-300m"
            runs = root / "runs"
            for mode in ("v03", "v04", "v04-var", "v04-cov"):
                path = runs / f"white-d50-{mode}-20261230-195628"
                (path / "step_00200").mkdir(parents=True)
                path.with_suffix(".log").touch()
            weights = []
            for run, label, steps, objective in a.jobs(root):
                folder = run / f"step_{steps:05d}"
                folder.mkdir(parents=True, exist_ok=True)
                (run / "args.json").write_text(
                    json.dumps(
                        dict(
                            pair=a.dd.LATE_PAIR,
                            objective=objective,
                            steps=steps,
                            smoke=False,
                            batch=64,
                            lr=2e-5,
                        )
                    )
                )
                (run / "metrics.jsonl").write_text(
                    json.dumps(dict(step=steps, dolma_nll=2.36))
                )
                (folder / "checkpoint_complete").touch()
                rolling = run / "rolling" / f"step_{steps - 50:05d}"
                rolling.mkdir(parents=True)
                (rolling / a.WEIGHT).write_bytes(b"rolling")
                (rolling.parent / "latest").symlink_to(rolling.name)
                w = folder / a.WEIGHT
                w.write_bytes(label.encode())
                weights.append((w, digest(w)))
            self.assertEqual(len(weights), 11)
            hashes = {"teacher/config.json": "a", "teacher/tokenizer.json": "b"}
            with (
                patch.object(a.dd, "verified", return_value=hashes),
                patch.object(
                    a,
                    "publish_export",
                    side_effect=weights[:-1]
                    + [ValueError("remote mismatch")]
                    + weights,
                ),
            ):
                with self.assertRaisesRegex(ValueError, "remote mismatch"):
                    a.archive(None, root)
                self.assertTrue(all(w.exists() for w, _ in weights))
                self.assertTrue(
                    all(
                        (w.parents[1] / "rolling/latest" / a.WEIGHT).is_file()
                        for w, _ in weights
                    )
                )
                # Simulate the prior script already cleaning one final.
                old = weights[0][0]
                old.unlink()
                (old.parent / "checkpoint_complete").unlink()
                (old.parent / "hf_verified.json").write_text("{}")
                a.archive(None, root)
                self.assertTrue(
                    all(not (w.parents[1] / "rolling").exists() for w, _ in weights)
                )
                self.assertFalse(any(w.exists() for w, _ in weights))

    def test_external_rolling(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "rolling").symlink_to(root)
            with self.assertRaises(ValueError):
                a.discard_rolling(root / "step_00200")

    def test_d52_selection(self):
        import archive_d52 as d

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = root / "runs"
            for mode in ("output", "v05", "v05-balanced"):
                p = runs / f"white-d50-{mode}-20261230-214422"
                (p / "step_00200").mkdir(parents=True)
                p.with_suffix(".log").touch()
            for series, stamp, modes in (
                ("d51", "20261230-223523", d.ABLATIONS),
                ("d52", "20261231-000320", d.HIDDEN_ABLATIONS),
            ):
                folder = runs / f"ablation-{series}-{stamp}"
                folder.mkdir()
                summary = {
                    mode: dict(
                        run=str(runs / f"channels-{mode}-{series}-{letter}-{stamp}")
                    )
                    for letter, mode in zip("abcdefgh", modes)
                }
                (folder / "summary.json").write_text(json.dumps(summary))
            self.assertEqual(len(set(d.jobs(root))), 16)
            summary["pca-local"]["run"] = str(root / "outside")
            (folder / "summary.json").write_text(json.dumps(summary))
            with self.assertRaises(ValueError):
                list(d.jobs(root))
