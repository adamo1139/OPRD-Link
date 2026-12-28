import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import subprocess

import torch
from geometry import file_hash
from link_v4 import next_share, terms
import queue_v05 as q


class GeometryTest(unittest.TestCase):
    def test_schedule(self):
        for v, w in [(0.04, 0), (0.025, 0.375), (0.019, 0.75), (0.028, 0.15)]:
            self.assertAlmostEqual(next_share([v] * 50), w)
        self.assertEqual(next_share([0.01] * 49), 0)

    def test_bw_diagonal(self):
        x = torch.tensor([[[1.0, 0.0], [-1.0, 0.0], [0.0, 2.0], [0.0, -2.0]]])
        result = terms(x, x.flip(-1), "bw")
        torch.testing.assert_close(result["geo_bw"], result["geo_var"])
        self.assertLess(float(terms(x, x.flip(-1), "spectrum")["geo_spectrum"]), 1e-7)

    def test_short_batches(self):
        for mode in ("bw", "spectrum"):
            for n in (1, 3, 200):
                x = torch.randn(2, n, 128, requires_grad=True)
                loss = terms(x, torch.randn_like(x), mode)["geo_" + mode].mean()
                loss.backward()
                self.assertTrue(torch.isfinite(x.grad).all())


class QueueTest(unittest.TestCase):
    def test_overnight(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            base = root / "models" / q.STUDENT
            data = root / "data"
            runs = root / "runs"
            runs.mkdir()
            for f in [
                data / "manifest.json",
                data / "train.jsonl",
                data / "val.jsonl",
                base / "config.json",
                base / q.WEIGHTS,
                root / "adapter/white-v03.pt",
            ]:
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text("test")

            def train(cmd, env):
                mode = cmd[-1]
                for arg, val in [
                    ("--save-every", "200"),
                    ("--steps", "200"),
                    ("--rolling-save-every", "0"),
                ]:
                    self.assertEqual(cmd[cmd.index(arg) + 1], val)
                run = Path(env["LINK_OUT"])
                folder = run / "step_00200"
                folder.mkdir(parents=True)
                (folder / q.WEIGHTS).write_bytes(mode.encode())
                (folder / "checkpoint_complete").touch()
                (run / "args.json").write_text(
                    json.dumps(
                        dict(
                            student=str(base),
                            var_curriculum=mode,
                            steps=200,
                            lr=1e-5,
                            objective="link-v4",
                            balance_shares=[0.5, 0, 0.5],
                            power_weight=0,
                            global_batch_size=64,
                            replay_batch=8,
                            rolling_save_every=0,
                            save_every=200,
                        )
                    )
                )
                rows = [dict(step=i, secondary_target=0) for i in range(1, 201)]
                rows.append(dict(step=200, eval=True, fixed_nll=0.7, truncated=0.25))
                (run / "metrics.jsonl").write_text("\n".join(map(json.dumps, rows)))
                return subprocess.CompletedProcess(cmd, 0)

            def upload(folder, ref, repo, card, enabled, receipt):
                self.assertTrue(enabled)
                digest = file_hash(folder / q.WEIGHTS)
                receipt.write_text(json.dumps(dict(url=repo, sha256=digest)))
                return digest

            with (
                patch.dict(os.environ, LINK_ROOT=d, LINK_ASSETS=d, SFT_DATA=str(data)),
                patch.object(q.HfApi, "whoami"),
                patch.object(q.subprocess, "run", side_effect=train) as runner,
                patch.object(q, "publish", side_effect=upload) as pub,
            ):
                q.main()
                q.main()
                self.assertEqual(runner.call_count, 5)
                self.assertEqual(len(set(c.args[2] for c in pub.call_args_list)), 5)
                self.assertEqual(len(list(runs.rglob("published.json"))), 5)
                self.assertEqual(list(runs.rglob(q.WEIGHTS)), [])
                self.assertTrue((base / q.WEIGHTS).is_file())
                run = runs / "link-v05-bw-200"
                (run / "published.json").unlink()
                folder = run / "step_00200"
                (folder / q.WEIGHTS).write_bytes(b"bw")
                (folder / "checkpoint_complete").touch()
                with (
                    patch.object(q, "publish", side_effect=OSError),
                    patch.object(q.time, "sleep"),
                    patch.object(q.traceback, "print_exc"),
                ):
                    with self.assertRaises(SystemExit):
                        q.main()
                self.assertTrue((folder / q.WEIGHTS).exists())
                q.main()
                self.assertEqual(runner.call_count, 5)
