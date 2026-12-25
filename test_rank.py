import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import torch
from probe_channels import stats, split, projections
from probe_rank import run
from probe_whiten import fit_transform, prepare, graphs
from probe_v03 import reference
from probe_objectives import teacher_data, losses
from test_link import tiny


class Tests(unittest.TestCase):
    def test_covariance(self):
        x = torch.randn(13, 8, dtype=torch.float64) + 2
        mu, w = fit_transform(x.sum(0, True), x.T @ x, len(x), 0.1)
        cov = (x - mu).T @ (x - mu) / len(x)
        torch.testing.assert_close(
            w @ w.T,
            torch.linalg.inv(
                cov + 0.1 * cov.diag().mean() * torch.eye(8, dtype=x.dtype)
            ),
        )

    def test_channels(self):
        x = torch.arange(16.0).view(8, 2)
        qkv = split(x, (1, 2, [("Q", 4), ("K", 2), ("V", 2)]))
        torch.testing.assert_close(qkv["K"], x[4:6])
        self.assertAlmostEqual(stats(torch.eye(4), 2)["pr"], 4.0)
        m = torch.zeros(6, 4)
        m[5, 3] = 3
        self.assertEqual(stats(m, 2)["heads"][0], (2, 1.0))
        self.assertEqual(stats(m, 2, True)["heads"][0], (1, 1.0))

    def test_all(self):
        torch.manual_seed(12)
        models = [tiny(16, 2).requires_grad_(False), tiny(24, 3).requires_grad_(False)]
        rows = [
            dict(ids=torch.randint(1, 63, (9,)).tolist(), start=3) for _ in range(10)
        ]
        vocabs = [torch.arange(64)] * 2
        refs = [
            reference(
                m, rows[:2], rows[2:3], [1, 2], [[0, 1, 2]], SimpleNamespace(shrink=8.0)
            )
            for m in models
        ]
        edges = dict(raw=[0, 1, 3], pool0=[0, 2, 3], conditional=[0, 1, 3])
        transforms = [
            prepare(m, f, rows[:2], rows[2:3], [[0, 1, 2]], plan, "cpu", 0.1)
            for m, f, plan in zip(
                models, refs, (dict(pool0=[0, 1, 2], conditional=[0, 1, 2]), edges)
            )
        ]
        names = ["pool0", "conditional"]
        data = teacher_data(models, refs, vocabs, rows[3], edges, names)
        actual = next(graphs(models, refs, vocabs, rows[3], edges, transforms, names))
        torch.testing.assert_close(
            actual, losses(models[0], refs[0], vocabs[0], rows[3], data, names, 1)
        )
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(work="cpu", out=Path(tmp), batch=2, lr=5e-6)
            run(
                models,
                refs,
                vocabs,
                edges,
                transforms,
                rows[3:6],
                {"dev/code": rows[6:8]},
                {"code": rows[8:]},
                projections(models[0], [1, 2]),
                args,
            )
            steps = json.loads((args.out / "steps.json").read_text())
            self.assertEqual(len(steps), 9)
            self.assertIn("bf16", steps["white_mix"]["sites"]["01/Q"])
            self.assertTrue(all(not p.requires_grad for p in models[0].parameters()))
