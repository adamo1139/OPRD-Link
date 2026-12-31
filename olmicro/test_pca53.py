import unittest
from types import SimpleNamespace
import torch
import d48
import pca53


class TestPCA(unittest.TestCase):
    def test_extend(self):
        q = torch.linalg.qr(torch.randn(2, 32, 32)).Q
        m2 = (q * torch.arange(32.0, 0.0, -1)) @ q.mT
        basis = pca53.extend(q[:, :, :8], m2)
        self.assertTrue(torch.equal(q[:, :, :8], basis[:, :, :8]))
        torch.testing.assert_close(
            (q.mT @ basis).abs(), torch.eye(32).expand(2, -1, -1), atol=2e-5, rtol=0
        )

    def test_modes(self):
        x = torch.randn(5, 1024, requires_grad=True)
        y = torch.randn_like(x)
        mean = torch.randn(1, 1024)
        full = torch.eye(1024)[None]
        for mode, dim in zip(
            d48.PCA_ABLATIONS, [1024, 256, 256, 512, 1024], strict=True
        ):
            left = dict(channel=8)
            right = dict(hidden=dict(mean=mean, basis=full[:, :, :256]))
            rng = torch.random.get_rng_state()
            pca53.configure(SimpleNamespace(left=left, right=right), mode, 221, full)
            self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
            self.assertEqual(left["pca_groups"].shape, (1, 4, dim))
            self.assertEqual(
                right["hidden"]["mean"].count_nonzero().item(),
                0 if mode == "uncentered" else 1024,
            )
            loss, _ = d48.geometry(
                "channels",
                {-1: x, 0: x},
                [],
                {-1: y, 0: y},
                [],
                left,
                right,
                ablation=mode,
            )
            grad = torch.autograd.grad(loss, x)[0]
            self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)
            if mode == "center":
                baseline = loss.detach()
            if mode == "wide1024":
                torch.testing.assert_close(loss, baseline)
