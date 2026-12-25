import json
from itertools import combinations
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from probe_v03 import run, select
from relational import Reference, pool, partition, segment_cost, target, trajectory
from test_link import tiny


class Tests(unittest.TestCase):
    def test_partition(self):
        for flow in (True, False):
            x, t = torch.randn(3, 30), torch.randn(7, 30)
            cost = segment_cost(x, t, flow)
            paths = [[0, *b, 7] for b in combinations(range(1, 7), 2)]
            for path in paths:
                y = target(t, path, flow)
                torch.testing.assert_close(
                    cost[range(3), path[:-1], path[1:]], (x - y).square().mean(1)
                )
                if flow:
                    torch.testing.assert_close(y.sum(0), t.sum(0))
            self.assertEqual(
                partition(cost),
                min(
                    paths, key=lambda p: float((x - target(t, p, flow)).square().sum())
                ),
            )

    def test_invariance(self):
        x = torch.randn(5, 11, 7)
        a = torch.randn(5, 5, 7)
        mean = torch.randn(5, 20, 7)

        def get(rot):
            ref = Reference([1, 2], 2)
            ref.update(mean @ rot, [1, 2] * 10)
            ref.finish(a @ rot, [1, 2, 1, 2, 3])
            return ref.features(x @ rot, [1, 2] * 5 + [3], (1, 4, 0))

        left, right = get(torch.eye(7)), get(torch.linalg.qr(torch.randn(7, 7)).Q)
        for q in left:
            torch.testing.assert_close(left[q], right[q])
        torch.testing.assert_close(pool(x, 4)[:, -1], x[:, 8:].mean(1))

    def test_end_to_end(self):
        torch.manual_seed(3)
        models = [tiny(16, 2).requires_grad_(False), tiny(24, 3).requires_grad_(False)]
        rows = [
            dict(
                ids=torch.randint(1, 63, (10,)).tolist(),
                start=3,
                id=f"{i}:1",
                positions=[5],
                split="val" if i >= 9 else "fit",
            )
            for i in range(13)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                center=4,
                bank=2,
                plan=3,
                responses=4,
                keys=8,
                anchors=6,
                shrink=2,
                coordinates=256,
                seed=1,
                blocks=[1, 2],
                out=Path(tmp),
            )
            groups = select(rows, args)
            args.compare = "same"
            args.compare_device = "cpu"
            with patch("probe_v03.load", return_value=models[0]):
                run(
                    models,
                    groups,
                    [("math", 0, dict(ids=[1, 3, 5, 7, 9], start=2))],
                    torch.arange(64),
                    args,
                )
            align = json.loads((args.out / "alignment.json").read_text())
            self.assertEqual(align["cal_val"], align["compare/cal_val"])
            data = json.loads((args.out / "gradients.json").read_text())
            self.assertGreater(
                data["groups"]["01/block"]["metrics"]["conditional"]["norm"], 0
            )
            self.assertIn("nll", data["groups"]["02/block"]["transfer"]["math"]["ffn"])
            self.assertTrue(
                all(
                    not p.requires_grad and p.grad is None
                    for m in models
                    for p in m.parameters()
                )
            )
            self.assertEqual(trajectory(models[0], rows[0], "cpu")[0].shape, (5, 7, 16))
