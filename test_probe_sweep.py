import copy
from pathlib import Path
import tempfile
import unittest
import torch
from test_link import fixture
from probe_sweep import run, gram, spectrum, variants, restore


class SweepTest(unittest.TestCase):
    def test_spectrum(self):
        w = torch.randn(40, 12)
        g = gram(w, torch.arange(40))
        c = w - w.mean(0)
        torch.testing.assert_close(g, c.T @ c)
        s = spectrum(g, dict(full=torch.eye(12)))
        self.assertAlmostEqual(s["full"], 1.0)
        self.assertAlmostEqual(
            s["singular"][0], float(torch.linalg.svdvals(c)[0]), places=4
        )
        self.assertEqual(len(list(variants(16))), 61)

    def test_run(self):
        with tempfile.TemporaryDirectory() as root:
            b, t, _, _, rows, opt, _ = fixture(root)
            opt.adapter = opt.out = Path(root)
            opt.positions = 4
            link = copy.deepcopy(b)
            with torch.no_grad():
                link.model.layers[0].mlp.down_proj.weight.add_(0.1)
            old = link.model.layers[0].mlp
            with self.assertRaises(RuntimeError):
                with restore(link, b.model.layers, "mlp", [0]):
                    raise RuntimeError
            self.assertIs(old, link.model.layers[0].mlp)
            run([t, b, link], [("cal_val", 0, rows[0])], torch.arange(64), opt)
            self.assertIn("mlp_01", (opt.out / "results.md").read_text())
            self.assertIs(old, link.model.layers[0].mlp)
