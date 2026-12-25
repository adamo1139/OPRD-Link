import unittest
import tempfile
import json
from types import SimpleNamespace
from pathlib import Path
import torch
from probe_domains import pairs
from probe_objectives import Spectral, forward, WINDOWS, grams, GRAMS
from probe_step import virtual_step
from probe_transfer import run, reference
from test_link import tiny


class Tests(unittest.TestCase):
    def test_domain(self):
        rows = list(pairs())
        self.assertEqual(len(set(p for d, p, a in rows)), 192)
        for group in (rows[:128], rows[128:]):
            for d in ("math", "code", "chat", "logic"):
                self.assertEqual(
                    sum(name == d for name, _, _ in group), len(group) // 4
                )

    def test_spectral(self):
        for power in [0.25, 0.5]:
            x = torch.eye(3, dtype=torch.double, requires_grad=True)
            self.assertTrue(
                torch.autograd.gradcheck(lambda z: Spectral.apply(z, power), x)
            )
        x = torch.randn(3, 5, 8, requires_grad=True)
        a = grams(x, GRAMS)
        b = grams(x @ torch.linalg.qr(torch.randn(8, 8)).Q, GRAMS)
        for k in a:
            torch.testing.assert_close(a[k], b[k], atol=2e-5, rtol=1e-4)
        sum(z.sum() for z in a.values()).backward()
        self.assertTrue(x.grad.isfinite().all())

    def test_window(self):
        s = tiny(16, 4)
        r = dict(ids=[1, 3, 4, 5], start=2)
        x, h = forward(s, r)
        p = next(s.model.layers[0].parameters())
        self.assertGreater(torch.autograd.grad(h.sum(), p)[0].norm(), 0)
        y, j = forward(s, r, 2)
        torch.testing.assert_close(x, y)
        self.assertIsNone(torch.autograd.grad(j.sum(), p, allow_unused=True)[0])

    def test_restore(self):
        s = torch.nn.Linear(8, 2).bfloat16().requires_grad_(False)
        backup = [p.clone() for p in s.parameters()]
        masters = [p.float().requires_grad_() for p in backup]
        opt = torch.optim.AdamW(masters, lr=0.002, weight_decay=0)
        for p in masters:
            p.grad = torch.ones_like(p)
        torch.nn.utils.clip_grad_norm_(masters, 1.0)
        opt.step()
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with virtual_step(
                s, lambda: sum(p.sum() for p in s.parameters()).backward(), 0.002
            ):
                for p, m in zip(s.parameters(), masters):
                    self.assertTrue(torch.equal(p, m.bfloat16()))
                raise RuntimeError("abort")
        for p, b in zip(s.parameters(), backup):
            self.assertTrue(torch.equal(p, b))
            self.assertFalse(p.requires_grad)
            self.assertIsNone(p.grad)

    def test_suite(self):
        torch.manual_seed(4)
        models = [tiny(16, 2).requires_grad_(False), tiny(24, 3).requires_grad_(False)]
        rows = [
            dict(ids=torch.randint(1, 63, (9,)).tolist(), start=3) for _ in range(10)
        ]
        opt = SimpleNamespace(blocks=[1, 2], coordinates=256, seed=1, shrink=8.0)
        refs = [
            reference(m, rows[:1], rows[1:2], [1, 2], [[0, 1, 2]], opt) for m in models
        ]
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                svd_device="cpu", out=Path(tmp), batch=2, lr=5e-6, weight=0.1
            )
            run(
                models,
                refs,
                [torch.arange(64)] * 2,
                {k: [0, 1, 3] for k in WINDOWS},
                rows[2:6],
                {"dev/math": rows[6:8]},
                {"math": rows[8:]},
                opt,
                args,
            )
            self.assertEqual(len(json.loads((args.out / "steps.json").read_text())), 5)
            data = json.loads((args.out / "spectrum.json").read_text())
            for r in data["transfer"]:
                if not r["rank"]:
                    self.assertAlmostEqual(r["full"], r["sketch"], places=5)
            self.assertTrue(all(not p.requires_grad for p in models[0].parameters()))
