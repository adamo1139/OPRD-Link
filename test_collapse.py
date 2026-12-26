import unittest
from copy import deepcopy
import torch
from probe_collapse import evaluate, report, drift, geometry
from test_link import tiny


class CollapseTest(unittest.TestCase):
    @torch.no_grad()
    def test_fixed(self):
        torch.manual_seed(1)
        m = tiny(16, 2).eval()
        c = deepcopy(m)
        c.lm_head.weight.zero_()
        link = dict(
            sites=[0, 1],
            keys={},
            mean=torch.zeros(2, 1, 16),
            mu=torch.zeros(2, 1, 16),
            offset=torch.zeros(2, 1, 16),
            white=torch.eye(16).repeat(2, 1, 1),
            anchors=torch.randn(2, 16, 5),
        )
        rows = [dict(ids=[1, i, 4, 5, 6], start=2) for i in range(2, 6)]
        data = evaluate(
            [m, m, c], [link] * 3, rows, ["cpu"] * 3, torch.arange(64), [1, 2], 3
        )
        r = data["rows"][0]
        self.assertEqual(r["wc1000"]["wc"], [0, 0])
        self.assertEqual(r["run15"]["forward_kl"], 0)
        self.assertGreater(r["wc1000"]["forward_kl"], 0)
        expected = m(torch.tensor([rows[0]["ids"]])).logits[0, 1].log_softmax(-1)
        self.assertAlmostEqual(r["run15"]["first_nll"], -expected[4].item(), places=5)
        self.assertAlmostEqual(
            r["run15"]["lens"][-1][1], expected[3].exp().item(), places=5
        )
        self.assertAlmostEqual(drift(m, c)["lm_head.weight"]["relative"], 1)
        self.assertIn("wc1000", report("test", data))

    def test_rank(self):
        _, g = geometry(torch.ones(1, 4, 2))
        self.assertEqual(g["rank_pr"].item(), 0)
        _, g = geometry(torch.eye(4)[None])
        self.assertAlmostEqual(g["rank_pr"].item(), 3)
