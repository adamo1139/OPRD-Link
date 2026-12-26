import unittest
import torch

from link_v4 import terms, stop_reason


class LinkV4Test(unittest.TestCase):
    def test_scale_and_collapse(self):
        y = torch.randn(2, 32, 4)
        same = terms(y, y)
        small = terms(0.1 * y, y)
        self.assertLess(float(same["geo_corr"].abs().max()), 1e-5)
        self.assertLess(float(same["geo_var"].max()), 1e-7)
        self.assertGreater(float(small["geo_var"].min()), 0.8)
        self.assertGreater(float(terms(y.roll(1, 1), y)["geo_corr"].mean()), 0.1)
        for t in (y, y[:, :1], torch.zeros_like(y)):
            x = torch.zeros_like(t, requires_grad=True)
            out = terms(x, t)
            loss = sum(out[k].mean() for k in ("geo_corr", "geo_var", "geo_cov"))
            loss.backward()
            self.assertTrue(torch.isfinite(loss) and x.grad.isfinite().all())
            if t is y:
                self.assertGreater(float(x.grad.norm()), 0)

    def test_guard(self):
        base = dict(fixed_nll=0.6, truncated=0.2915, blank_fraction=0)
        self.assertIsNone(stop_reason(base, dict(base, truncated=0.3166)))
        for key, value in dict(
            fixed_nll=0.9, truncated=0.8593, blank_fraction=0.25
        ).items():
            self.assertEqual(stop_reason(base, dict(base, **{key: value})), key)

    def test_budget(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from unittest.mock import patch
        from link_v4 import checkpoint_budget

        with TemporaryDirectory() as folder, patch("shutil.disk_usage") as usage:
            (Path(folder) / "model.safetensors").write_bytes(b"x" * 10)
            usage.return_value.free = 2**30 + 9
            with self.assertRaises(OSError):
                checkpoint_budget(folder, folder, False)
            usage.return_value.free += 1
            self.assertTrue(checkpoint_budget(folder, folder, False))
            self.assertFalse(checkpoint_budget(folder, folder, True))
            usage.return_value.free += 10
            self.assertTrue(checkpoint_budget(folder, folder, True))

    def test_warm(self):
        import json
        from types import SimpleNamespace
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from geometry import identity
        from link_v4 import warm_start

        with TemporaryDirectory() as folder:
            run = Path(folder)
            ckpt = run / "rolling" / "step_00025"
            ckpt.mkdir(parents=True)
            for name in ("config.json", "tokenizer.json", "model.safetensors"):
                (run / name).write_bytes(b"base")
                (ckpt / name).write_bytes(
                    b"export" if name.endswith("safetensors") else b"base"
                )
            settings = dict(
                objective="link-v4",
                seed=0,
                global_batch_size=64,
                samples=1,
                replay_batch=8,
                replay_dir="sft",
                prompts="train",
                eval_prompts="val",
                eval_n=64,
                max_seq_len=2048,
                max_new_tokens=256,
            )
            (run / "args.json").write_text(
                json.dumps(dict(settings, student=folder, link_digest="abc"))
            )
            baseline = dict(step=0, eval=True, fixed_nll=0.6, truncated=0.29)
            (run / "metrics.jsonl").write_text(json.dumps(baseline))
            args = SimpleNamespace(**settings, student=str(ckpt), steps=200)
            with self.assertRaises(ValueError):
                warm_start(args, identity(run), "abc")
            (ckpt / "checkpoint_complete").touch()
            self.assertEqual(warm_start(args, identity(run), "abc"), (25, baseline))
            with self.assertRaises(ValueError):
                warm_start(args, identity(run), "bad")

    def test_cov5_and_nll_limit(self):
        from unittest.mock import patch
        from link_v4 import geometry

        pred = torch.randn(2, 8, 4, requires_grad=True)
        mb = [dict(z=torch.randn(1, 2, 8, 4))]
        with patch("link_v4.project", return_value=pred):
            old, stats = geometry({}, mb, dict(depth=2), 0, 1)
            new, _ = geometry({}, mb, dict(depth=2), 0, 1, cov_weight=5)
        torch.testing.assert_close(new - old, 4.9 * stats["geo_cov"])
        new.backward()
        self.assertTrue(pred.grad.isfinite().all())
        base = dict(fixed_nll=0.67079, truncated=0.28125, blank_fraction=0)
        for n in (0.92852, 0.97911, 2.01236):
            self.assertIsNone(stop_reason(base, dict(base, fixed_nll=n), 3))
        for key, v in dict(
            fixed_nll=2.01238, truncated=0.75, blank_fraction=0.2
        ).items():
            self.assertEqual(stop_reason(base, dict(base, **{key: v}), 3), key)
