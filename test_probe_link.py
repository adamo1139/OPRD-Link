import copy
import tempfile
import unittest
import torch
from probe_link import probe, gradient_probe, vocab_probe, transport, distribution
from test_link import fixture


class ProbeTest(unittest.TestCase):
    def test_matched(self):
        with tempfile.TemporaryDirectory() as root:
            s, t, sl, tl, rows, args, _ = fixture(root)
            args.top16_weight = 1.0
            models = [m.requires_grad_(False) for m in (t, s, copy.deepcopy(s))]
            row = dict(rows[0], positions=[3, 5])
            values, layers = probe(models, (sl, tl), row, args, True)
            self.assertEqual(values[0], values[1])
            t.lm_head = torch.nn.Linear(24, 70, bias=False).requires_grad_(False)
            values, _ = probe(models, (sl, tl), row, args, True, torch.arange(64))
            self.assertEqual(values[0], values[1])
            self.assertAlmostEqual(values[0]["kl"], values[1]["swap_head_kl"])
            self.assertTrue(
                all(
                    -1e-6 <= r["room"] and 0 <= r["coherence"] <= 1.00001
                    for r in layers
                )
            )
            gradients = gradient_probe(s, t, (sl, tl), row, args)
            self.assertEqual(len(gradients), 3)
            self.assertTrue(
                all(r["opd_norm"] > 0 and r["link_norm"] > 0 for r in gradients)
            )
            self.assertTrue(all(p.grad is None for m in models for p in m.parameters()))
            v = list(vocab_probe(models, range(64), 30))
            self.assertEqual(v[0]["overlap10"], 1.0)
            self.assertEqual(v[1]["cka"], v[2]["cka"])

    def test_ceiling(self):
        x = torch.tensor([[1.0, 0.0]])
        y = torch.stack([x, -x])
        out = transport(x, y, torch.ones(2), None, 2, 0.1, False)
        self.assertEqual(float(out["ceiling"]), 0.0)
        logits = torch.randn(4, 32)
        result = distribution(logits, logits, torch.arange(4), logits.topk(16).indices)
        self.assertEqual(float(result["kl"].sum()), 0.0)
        self.assertEqual(float(result["top16"].sum()), 0.0)

    def test_scale_and_mismatch(self):
        from probe_temperature import sweep

        logits = torch.randn(20, 32)
        grid = sweep(1.5 * logits, logits, torch.arange(20))
        self.assertEqual(min(grid, key=lambda r: r["forward"])["T"], 1.5)
        x = torch.eye(3)
        out = transport(x, x[None], torch.ones(1), None, 1, 0.1, False)
        self.assertEqual(float(out["specific"]), 1.0)
        self.assertEqual(float(out["mismatch"]), 0.0)

    def test_temperature_replay(self):
        import json
        from pathlib import Path
        from probe_link import replay
        from probe_temperature import GRID

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, group in enumerate(["cal_val", "cal_val", "math"]):
                meta = dict(group=group, index=i)
                scale = [
                    dict(T=t, forward=abs(t - (1.5 if i == 0 else 0.9))) for t in GRID
                ]
                for name, val in [("temperature", scale), ("paired", dict(kl=0.25))]:
                    with (root / (name + ".jsonl")).open("a") as f:
                        print(json.dumps(dict(**meta, base=val, final=val)), file=f)
            (root / "layers.jsonl").touch()
            replay(root)
            summary = (root / "summary.txt").read_text()
            self.assertIn("final T* 1.5 fit n 1", summary)
            self.assertIn("math n 1 T=1.5000 forward=0.6000", summary)
            self.assertIn("cal_val n 1 T=1.0000 forward=0.1000", summary)

    def test_weight_vjp(self):
        from probe_weights import measure, metrics

        with tempfile.TemporaryDirectory() as root:
            s, t, sl, tl, rows, args, _ = fixture(root)
            args.top16_weight = 1.0
            s.requires_grad_(False)
            t.requires_grad_(False)
            old = [p.clone() for p in s.parameters()]
            result = measure(s, t, (sl, tl), rows[:2], args, None, 1)
            self.assertGreater(result["block"]["ratio"], 0)
            self.assertAlmostEqual(metrics(1, 1, 0)["cos_opd_x1"], 2**-0.5)
            for x, p in zip(old, s.parameters()):
                self.assertFalse(p.requires_grad)
                self.assertIsNone(p.grad)
                self.assertTrue(torch.equal(x, p))
