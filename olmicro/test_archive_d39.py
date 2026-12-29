import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import archive_d39 as d


class TestArchive(unittest.TestCase):
    def test_verify_pair_before_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            jobs = []
            for mode, h, step in [("d39", 0, 900), ("diloco", 64, 192)]:
                run = root / "runs" / f"offline-rd-{mode}-train-20261229-000000"
                folder = run / f"rolling/step_{step:05d}"
                folder.mkdir(parents=True)
                (folder.parent / "latest").symlink_to(folder.name)
                (folder / "checkpoint_complete").touch()
                w = folder / d.WEIGHT
                w.write_bytes(mode.encode())
                (run / "args.json").write_text(
                    json.dumps(
                        dict(
                            pair=d.PAIR,
                            objective="offline_raw_mse_rd_cpt",
                            offline_rd=True,
                            smoke=False,
                            batch=64,
                            length=2048,
                            lr=2e-5,
                            cpt_share=0.1,
                            world_size=8,
                            dataset=dict(dataset=d.DATASET, revision=d.REV),
                            local_steps=h,
                            rolling_every=h or 50,
                            outer_lr=0.7,
                            outer_momentum=0.9,
                        )
                    )
                )
                (run / "metrics.jsonl").write_text(
                    json.dumps(
                        dict(
                            step=step,
                            targets=step * 64 * 2048,
                            outer_step=step // (h or 1),
                            eval_nll=8.1,
                        )
                    )
                    + "\n"
                    + '{"step":'
                )
                self.assertEqual(d.select(root, mode, h)[0], folder)
                jobs.append((w, d.digest(w)))
            with (
                patch.object(
                    d,
                    "publish_export",
                    side_effect=[jobs[0], ValueError("remote mismatch")],
                ),
                self.assertRaises(ValueError),
            ):
                d.archive(None, root)
            for w, _ in jobs:
                self.assertTrue(w.exists())
                self.assertTrue((w.parent.parent / "latest").is_symlink())
                (w.parent / "hf_verified.json").touch()
            for _ in range(2):
                with patch.object(d, "publish_export", side_effect=jobs):
                    d.archive(None, root)
                for w, _ in jobs:
                    self.assertFalse(w.exists())
                    self.assertFalse((w.parent.parent / "latest").is_symlink())
                    self.assertTrue((w.parent / "hf_verified.json").exists())
