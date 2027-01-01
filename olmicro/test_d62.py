import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import d62
import flex55


class TestD62(unittest.TestCase):
    def test_interrupted_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "args.json").write_text('{"dolma_eval_ids":[42,43]}')
            steps = (0, 1, 5, 50, 100, 150, 200)
            (path / "metrics.jsonl").write_text(
                "".join(
                    json.dumps(dict(step=i, dolma_nll=2.5, eval_nll=3)) + "\n"
                    for i in steps
                )
                + '{"step":'
            )
            (path / "windows.jsonl").write_text("[2,3]\n" * len(steps))
            ref = d62.reference(path, 200, [42, 43])
            self.assertEqual(
                d62.compare(ref, 150, 3.5, [1, 2]),
                dict(dolma_minus_d60=-1, dolma_minus_d60_se=0, wiki_minus_d60=0.5),
            )
            with self.assertRaises(ValueError):
                d62.reference(path, 200, [43, 42])

    def test_block_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = SimpleNamespace(
                out=Path(tmp),
                d62_source="D60",
                ranking_source=None,
                prefix=128,
                response=256,
            )
            net = SimpleNamespace(right={"hidden": {}})
            full = torch.eye(1024).expand(2, -1, -1)
            priority = torch.arange(1024, dtype=torch.float)
            with (
                patch.object(flex55.pca53, "wide", return_value=full),
                patch.object(
                    flex55,
                    "scores",
                    return_value=torch.stack([priority, priority.flip(0)]),
                ) as score,
                patch.object(flex55.dist, "all_reduce"),
            ):
                flex55.configure(net, torch.nn.Identity(), torch.arange(4096), a, 0, 8)
            torch.testing.assert_close(score.call_args.args[1], torch.arange(0, 128, 8))
            basis = net.right["hidden"]["basis"]
            torch.testing.assert_close(basis[0], full[0, :, -256:])
            torch.testing.assert_close(basis[1], full[1, :, :256])
            self.assertEqual(
                json.loads((a.out / "ranking.json").read_text())["overlap_with_d60"],
                [0, 256],
            )
