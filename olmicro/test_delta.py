import json
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from audit_delta import audit
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from audit_delta import compare, matrices
from delta import trace, DeltaKD, weights, gram, mapping, PAIR


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(11, 8)
        self.layers = nn.ModuleList(nn.Linear(8, 8) for _ in range(15))

    def forward(self, x, use_cache):
        x = self.emb(x)
        for layer in self.layers:
            x = layer(x)
        return SimpleNamespace(last_hidden_state=2 * x)


class TestDelta(unittest.TestCase):
    def test_gradient(self):
        torch.manual_seed(2)

        def model():
            m = nn.Module()
            m.model = Net()
            m.lm_head = nn.Linear(8, 11)
            return m

        s = model()
        t = model().requires_grad_(False)
        ids = torch.randint(11, (1, 19))
        sp, last = trace(s, ids[:, :-1])
        tp, _ = trace(t, ids[:, :-1])
        torch.testing.assert_close(last, 2 * sp[-1])
        torch.testing.assert_close(sp[0], s.model.emb(ids[0, :-1]))
        self.assertEqual(len(matrices(sp)), 68)
        w = weights(torch.rand(15, 15))
        loss, kl = DeltaKD(s, w)(ids, t)

        def direct(points):
            values = torch.diff(torch.stack(points), dim=0)
            x = values - values.mean(1, keepdim=True)
            return nn.functional.normalize((x @ x.transpose(-2, -1)).flatten(1))

        expected = (w * (1 - direct(sp) @ direct(tp).T)).sum() / 15
        torch.testing.assert_close(loss, expected)
        grads = [
            torch.autograd.grad(v, s.model.emb.weight, retain_graph=True)[0]
            for v in (loss, expected)
        ]
        torch.testing.assert_close(*grads)
        (loss + kl).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in s.parameters()))
        self.assertTrue(all(p.grad is None for p in t.parameters()))

    def test_audit_to_mapping(self):
        net = nn.Module()
        net.model = Net()
        net.config = SimpleNamespace(
            hidden_size=8, layer_types=["linear"] * 14 + ["full"]
        )
        mix = np.random.default_rng(42).integers(0, 11, size=(128, 13))
        with tempfile.TemporaryDirectory() as tmp, patch("audit_delta.dist.all_reduce"):
            root = Path(tmp)
            out = root / "runs" / "audit"
            out.mkdir(parents=True)
            audit(
                SimpleNamespace(root=root, out=out),
                dict(student=net, teacher=net),
                mix,
                dict(sha256="mix"),
                0,
                1,
            )
            report = root / "runs/d42-latest.json"
            w = mapping(report, "mix", 221, 4000)
            torch.testing.assert_close(w.sum(-1), torch.ones(15))
            data = json.loads(report.read_text())
            self.assertFalse(set(data["fit"]["ids"]) & set(data["check"]["ids"]))
            self.assertEqual(len(data["check"]["delta"]), 53)
            self.assertEqual(len(list(out.glob("*.csv"))), 8)
            mapping(report, "mix", 221, 4000, True)

    def test_unbiased_hsic(self):
        def hsic(x, y):
            n = len(x)
            k = (x @ x.T).fill_diagonal_(0)
            other = (y @ y.T).fill_diagonal_(0)
            return (
                (k * other).sum()
                + k.sum() * other.sum() / ((n - 1) * (n - 2))
                - 2 * k.sum(0).dot(other.sum(0)) / (n - 2)
            )

        x = torch.randn(19, 5, requires_grad=True)
        y = torch.randn(19, 6)
        c = gram(x, True).dot(gram(y, True))
        expected = hsic(x, y) / (hsic(x, x) * hsic(y, y)).sqrt()
        torch.testing.assert_close(c, expected)
        torch.testing.assert_close(
            torch.autograd.grad(c, x)[0], torch.autograd.grad(expected, x)[0]
        )

    def test_rotation(self):
        rot = torch.linalg.qr(torch.randn(5, 5)).Q

        def stats():
            x = torch.randn(30, 5)
            y = x @ rot
            torch.testing.assert_close(gram(x), gram(2 * y + 1))
            return [(x.T @ y)[None], x.square().sum()[None], y.square().sum()[None]]

        self.assertAlmostEqual(compare(stats(), stats())["aligned"][0], 1, places=5)

    def test_mapping(self):
        m = torch.rand(53, 53)
        w = weights(m[:15, :15])
        data = dict(
            weights=w.tolist(),
            fit=dict(delta=m.tolist()),
            pair=PAIR,
            sha256="mix",
            seed=221,
            sequences=4000,
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "report.json"
            p.write_text(json.dumps(data))
            torch.testing.assert_close(mapping(p, "mix", 221, 4000), w)
            with self.assertRaises(ValueError):
                mapping(p, "wrong", 221, 4000)
