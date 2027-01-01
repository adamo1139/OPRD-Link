import unittest

import torch

import d63


class Balance(unittest.TestCase):
    def test_share(self):
        p = torch.nn.Parameter(torch.ones(2))
        q = torch.nn.Parameter(torch.ones(1))
        masters = [torch.nn.Parameter(x.detach().clone()) for x in (p, q)]
        for scale in (2.0, 0.01):
            terms = (3 * p[0] + 4 * p[1], scale * q.sum())
            loss, stats = d63.balanced(terms, [p, q], masters, torch.ones(2), 0.5)
            w = min(5 / scale, 100)
            self.assertAlmostEqual(stats["cross_weight"].item(), w)
            self.assertAlmostEqual(
                stats["grad_share_cross"].item(), w * scale / (5 + w * scale)
            )
            self.assertEqual(stats["cross_capped"].item(), float(scale == 0.01))
            self.assertEqual(loss.item(), (7 + scale * w) / 2)
            torch.testing.assert_close(masters[0].grad, torch.tensor([1.5, 2.0]))
            torch.testing.assert_close(masters[1].grad, torch.tensor([scale * w / 2]))

    def test_no_signal(self):
        p = torch.nn.Parameter(torch.ones(1))
        with self.assertRaises(FloatingPointError):
            d63.balanced((p.sum(), 0 * p.sum()), [p], [p], torch.ones(2), 0.5)
