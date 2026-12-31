import unittest
import torch
import d56


class TestCross(unittest.TestCase):
    def test_coupling(self):
        x = torch.randn(11, 7, requires_grad=True)
        w = torch.randn(13, 7, requires_grad=True)
        ids = [0, 3, 7, 12]
        self.assertEqual(d56.cross_loss(x, x, w, w, ids).item(), 0)
        t = torch.randn(11, 5, requires_grad=True)
        v = torch.randn(13, 5, requires_grad=True)
        loss = d56.cross_loss(x, t, w, v, ids)
        loss.backward()
        self.assertTrue(x.grad.norm() > 0 and w.grad.norm() > 0)
        self.assertEqual(w.grad[1].norm(), 0)
        self.assertIsNone(v.grad)
        self.assertIsNone(t.grad)
        torch.testing.assert_close(loss, d56.cross_loss(x, t, w + 1, v, ids))
