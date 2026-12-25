import copy
import unittest
import torch
from probe_readout import positions, hidden, alignments, transform, swap_last, evaluate
from test_link import tiny


class TestReadout(unittest.TestCase):
    def test_rotation(self):
        torch.manual_seed(50)
        x = torch.randn(200, 16)
        q = torch.linalg.qr(torch.randn(16, 16)).Q
        y = x @ q
        test = torch.randn(30, 16)
        torch.testing.assert_close(
            transform(test, alignments(x, y))["rotate"], test @ q
        )
        torch.testing.assert_close(
            transform(test, alignments(x, y + 3))["centered"], test @ q + 3
        )

    @torch.no_grad()
    def test_interventions(self):
        torch.manual_seed(5)
        base = tiny(16, 2)
        link = copy.deepcopy(base)
        teacher = tiny(24, 3)
        link.model.layers[-1] = tiny(16, 2).model.layers[-1]
        link.get_input_embeddings().weight.normal_()
        original = copy.deepcopy(link.state_dict())
        row = dict(ids=[1, 4, 18, 3, 7, 9, 10], start=3)
        pos = positions(row, 10)
        self.assertEqual(pos, [3, 4, 5, 6])
        h = hidden(link, row, pos)[1]
        expected = link.model(torch.tensor([row["ids"]])).last_hidden_state[0, 2:6]
        torch.testing.assert_close(h, expected)
        repl = copy.deepcopy(base.model.layers[-1])
        old = link.model.layers[-1]
        with self.assertRaises(RuntimeError):
            with swap_last(link, repl):
                raise RuntimeError
        self.assertIs(old, link.model.layers[-1])
        x = torch.randn(60, 16)
        metrics = evaluate(
            base, link, teacher, row, pos, torch.arange(64), alignments(x, x), repl
        )
        self.assertAlmostEqual(metrics["both"]["base_kl"], 0, places=6)
        for key in ["last", "embed", "link50"]:
            self.assertGreater(metrics[key]["base_kl"], 1e-6)
        for k, t in link.state_dict().items():
            self.assertTrue(torch.equal(t, original[k]))
