import unittest
import torch

from link_v4 import terms, stop_reason


class LinkV4Test(unittest.TestCase):
    def test_scale_and_collapse(self):
        y = torch.randn(2, 32, 4)
        same = terms(y, y)
        small = terms(0.1 * y, y)
        self.assertLess(float(same["geo_corr"].abs().max()), 1e-5)
        self.assertLess(float(same["geo_var"].max()), 1e-7)
        self.assertGreater(float(small["geo_var"].min()), 0.8)
        self.assertGreater(float(terms(y.roll(1, 1), y)["geo_corr"].mean()), 0.1)
        for t in (y, y[:, :1], torch.zeros_like(y)):
            x = torch.zeros_like(t, requires_grad=True)
            out = terms(x, t)
            loss = sum(out[k].mean() for k in ("geo_corr", "geo_var", "geo_cov"))
            loss.backward()
            self.assertTrue(torch.isfinite(loss) and x.grad.isfinite().all())
            if t is y:
                self.assertGreater(float(x.grad.norm()), 0)

    def test_guard(self):
        base = dict(fixed_nll=0.6, truncated=0.2915, blank_fraction=0)
        self.assertIsNone(stop_reason(base, dict(base, truncated=0.3166)))
        for key, value in dict(
            fixed_nll=0.9, truncated=0.8593, blank_fraction=0.25
        ).items():
            self.assertEqual(stop_reason(base, dict(base, **{key: value})), key)
