import copy
import unittest
import torch
import functional70 as f


class Backbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(13, 6)
        self.layers = torch.nn.ModuleList([torch.nn.Linear(6, 6) for _ in range(3)])
        self.norm = torch.nn.LayerNorm(6)

    def forward(self, tokens, use_cache=False):
        x = self.embed_tokens(tokens)
        for layer in self.layers:
            x = x + layer(x)
        return self.norm(x)


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Backbone()
        self.lm_head = torch.nn.Linear(6, 13, bias=False)


class FunctionalTest(unittest.TestCase):
    def test_loss_and_all_layer_gradients(self):
        torch.manual_seed(42)
        teacher = Net()
        student = copy.deepcopy(teacher)
        tokens = torch.randint(0, 13, (2, 5))
        mask = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.bool)
        ids = torch.arange(8)
        with torch.no_grad():
            target = f.capture(teacher, tokens, 2, ids, False)
        for mode in ("state", "delta"):
            student.zero_grad()
            objective = f.Objective(student, mode)
            self.assertLess(objective(tokens, mask, target, ids).item(), 1e-10)
            with torch.no_grad():
                student.model.layers[0].weight.add_(0.1 * torch.randn(6, 6))
            loss = objective(tokens, mask, target, ids)
            loss.backward()
            self.assertGreater(loss.item(), 0)
            for layer in student.model.layers:
                self.assertGreater(layer.weight.grad.norm().item(), 0)
            self.assertGreater(student.lm_head.weight.grad.norm().item(), 0)
            self.assertGreater(student.model.norm.weight.grad.norm().item(), 0)
            student = copy.deepcopy(teacher)

    def test_excluded_tokens(self):
        s = [torch.randn(2, 3, 5, requires_grad=True) for _ in range(2)]
        t = [torch.randn(2, 3, 5) for _ in range(2)]
        mask = torch.tensor([[1, 1, 1], [1, 0, 0]], dtype=torch.bool)
        f.loss_for_states(s, t, mask, "delta").backward()
        self.assertEqual(s[1].grad[1, 1:].abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
