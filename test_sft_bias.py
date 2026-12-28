import unittest
import torch
from torch.utils.checkpoint import checkpoint
from sft_bias import RouterBias


class Gate(torch.nn.Module):
    top_k = 2

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.eye(4), requires_grad=False)
        self.register_buffer("expert_bias", torch.zeros(4))

    def forward(self, x):
        logits = x @ self.weight
        ids = (logits + self.expert_bias).topk(2).indices
        return ids, logits.gather(-1, ids)


class TestBias(unittest.TestCase):
    def test_adamw_and_bias(self):
        import pipeline

        g = Gate()
        g.weight.requires_grad_(True)
        tracker = RouterBias([g], 0.001)
        pairs = pipeline.masters(g)
        master = dict(pairs)[g.weight]
        opt = torch.optim.AdamW([master], lr=1e-5, weight_decay=0)
        x = torch.tensor([[3., 2., 1., 0.]])
        with tracker.capture(torch.tensor([[True]])):
            y = checkpoint(g, x, use_reentrant=False)[1]
        y.square().sum().backward()
        self.assertGreater(master.grad.norm().item(), 0)
        opt.step()
        tracker.update(1)
        self.assertGreater((master - g.weight).norm().item(), 0)
        self.assertGreater(g.expert_bias.norm().item(), 0)

    def test_padding_and_recompute(self):
        g = Gate()
        tracker = RouterBias([g], 0.001)
        x = torch.tensor(
            [[3.0, 2, 1, 0], [1.0, 0, 3, 2], [4.0, 3, 2, 1]], requires_grad=True
        )
        for _ in range(2):
            with tracker.capture(torch.tensor([[True, False, True]])):
                y = checkpoint(lambda z: g(z)[1].square(), x, use_reentrant=False)
            y.sum().backward()
        g.eval()(x)
        self.assertEqual(tracker.counts[0].tolist(), [4, 4, 0, 0])
        metrics = tracker.update(4)
        torch.testing.assert_close(
            g.expert_bias, torch.tensor([-0.001, -0.001, 0.001, 0.001])
        )
        self.assertEqual(metrics["router_peak_over_mean"], 2)
        self.assertEqual(metrics["router_unused_per_layer"], 2)
        self.assertEqual(tracker.counts[0].sum(), 0)
        self.assertIsNone(g.weight.grad)
        with self.assertRaises(RuntimeError):
            tracker.update(4)

    def test_centered_independent_layers(self):
        a, b = Gate(), Gate()
        tracker = RouterBias([a, b], 0.001)
        tracker.counts[0].copy_(torch.tensor([3, 1, 1, 1]))
        tracker.counts[1].copy_(torch.tensor([2, 2, 1, 1]))
        tracker.update(3)
        torch.testing.assert_close(
            a.expert_bias, torch.tensor([-0.0015, 0.0005, 0.0005, 0.0005])
        )
        torch.testing.assert_close(
            b.expert_bias, torch.tensor([-0.001, -0.001, 0.001, 0.001])
        )
