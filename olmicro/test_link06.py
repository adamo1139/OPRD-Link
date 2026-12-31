import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import link06


class Link06(unittest.TestCase):
    def test_prompts(self):
        order = torch.randperm(24)
        reserved = torch.tensor([1, 4, 8, 12])
        seq = link06.prompts(order, reserved, 61, 221)
        self.assertEqual(len(seq), 61)
        for part in seq[:60].split(20):
            self.assertEqual(
                set(part.tolist()), set(range(24)) - set(reserved.tolist())
            )
        self.assertTrue(torch.equal(seq[:15], link06.prompts(order, reserved, 15, 221)))

    def test_mixed_depth_width(self):
        def side(n, width):
            s = dict(
                hidden=dict(mean=torch.zeros(n, width), basis=torch.randn(n, width, 6))
            )
            states = [torch.randn(32, width) for _ in range(n + 1)]
            s["bank"] = link06.bank(states, s)
            return s, states

        left, x = side(2, 8)
        right, y = side(5, 11)
        weights, _ = link06.mapping(x[:-1], y[:-1], False)
        torch.testing.assert_close(weights.sum(1), torch.ones(2))
        left["edges"] = [
            [(j, w) for j, w in enumerate(row) if w] for row in weights.tolist()
        ]
        left["groups"] = link06.d48.native_groups(32, 2, 221, "cpu")
        for t in x[:-1]:
            t.requires_grad_()
        loss = link06.hidden_loss(x, y, left, right)
        expected = (
            sum(
                w
                * link06.distance(
                    link06.profile(x[i], left, i),
                    link06.profile(y[j], right, j),
                    left["groups"][i],
                )
                for i, edges in enumerate(left["edges"])
                for j, w in edges
            )
            / 2
        )
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(
            torch.autograd.grad(loss, x[:-1]), torch.autograd.grad(expected, x[:-1])
        )

    def test_budget_and_best(self):
        self.assertFalse(link06.timed_stop(28739, 28800))
        self.assertTrue(link06.timed_stop(28740, 28800))
        with tempfile.TemporaryDirectory() as tmp:
            a = SimpleNamespace(out=Path(tmp), root=Path(tmp))
            with patch.object(link06, "export", side_effect=lambda s, r, d: d.mkdir()):
                link06.save_best(None, a, 5, 0)
                link06.save_best(None, a, 50, 5)
            self.assertFalse((a.out / "best/step_00005").exists())
            self.assertEqual(
                (a.out / "best/latest").resolve(), a.out / "best/step_00050"
            )
