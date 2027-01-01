import unittest
import torch
import sim69


class SimOPDTest(unittest.TestCase):
    def test_mask_and_relational_loss(self):
        torch.manual_seed(7)
        hidden = torch.randn(3, 6, 5, requires_grad=True)
        mask = torch.tensor([[1, 1, 1], [1, 1, 0], [1, 0, 0]], dtype=torch.bool)
        vectors = sim69.response_vectors(hidden, mask)
        expected = torch.nn.functional.normalize(hidden[1, 3:5], dim=-1).mean(0)
        torch.testing.assert_close(vectors[1], expected)
        teacher = torch.randn(3, 7, requires_grad=True)
        sb = torch.randn(9, 5, requires_grad=True)
        tb = torch.randn(9, 7, requires_grad=True)
        loss = sim69.similarity_loss(vectors, teacher, sb, tb)
        loss.backward()
        self.assertIsNotNone(hidden.grad)
        self.assertIsNone(teacher.grad)
        self.assertIsNone(sb.grad)
        self.assertIsNone(tb.grad)
        self.assertEqual(hidden.grad[1, -1].abs().sum().item(), 0)

    def test_fifo(self):
        a, b = torch.arange(8).view(4, 2).float(), torch.arange(12).view(4, 3).float()
        bank = sim69.append_bank(None, a, b, capacity=3)
        torch.testing.assert_close(bank[0], a[-3:])
        bank = sim69.append_bank(bank, a[:1], b[:1], capacity=3)
        torch.testing.assert_close(bank[0], torch.cat([a[-2:], a[:1]]))


if __name__ == "__main__":
    unittest.main()
