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
