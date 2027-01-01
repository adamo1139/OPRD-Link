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

    def test_cross_and_projection(self):
        p = torch.nn.Parameter(torch.ones(2))
        m = torch.nn.Parameter(torch.zeros(2))
        for share, project, sign, expected, actual in [
            (1, False, -1, [2.0, 0.0], 1),
            (0.8, False, -1, [17.0, 4.0], 0.8),
            (0.5, True, -1, [5.0, 4.0], 5 / 9),
            (0.5, True, 1, [8.0, 4.0], 0.5),
        ]:
            terms = (sign * 3 * p[0] + 4 * p[1], 2 * p[0])
            _, stats = d63.balanced(
                terms, [p], [m], torch.ones(1), share, project=project
            )
            self.assertAlmostEqual(stats["grad_share_cross"].item(), actual)
            torch.testing.assert_close(m.grad, torch.tensor(expected))
            if project:
                self.assertEqual(stats["projection_active"].item(), float(sign < 0))

    def test_microbatch_global_balance(self):
        torch.manual_seed(7)
        p = torch.nn.Parameter(torch.randn(4))
        x = torch.randn(9, 4)
        y = torch.randn(9)
        mask = torch.tensor([1, 1, 0, 1, 1, 1, 0, 1, 1], dtype=torch.bool)
        master_full = torch.nn.Parameter(p.detach().clone())
        master_split = torch.nn.Parameter(p.detach().clone())

        def losses(a, b):
            v = x[a:b] @ p
            return (v[mask[a:b]].square().sum(), ((v - y[a:b])[mask[a:b]] ** 2).sum())

        obj1, stats1 = d63.balanced(losses(0, 9), [p], [master_full], mask, 0.5)
        obj2, stats2 = d63.balanced_chunks(
            (losses(i, min(i + 4, 9)) for i in range(0, 9, 4)),
            [p],
            [master_split],
            mask,
            0.5,
        )
        torch.testing.assert_close(master_full.grad, master_split.grad)
        torch.testing.assert_close(obj1, obj2)
        for key in stats1:
            torch.testing.assert_close(stats1[key], stats2[key])
