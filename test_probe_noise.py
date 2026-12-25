from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
import torch
from calibration import calibrate
from features import blocks
from probe_component_grad import gradients
from probe_components import CHANNELS, mapped
from probe_noise import sample_coordinates, response, gram_groups, noise, paired, stats
from probe_weights import matrices
from test_link import fixture
import json


def verify(tmp, s=None, t=None):
    s, t, _, _, rows, args, _ = fixture(tmp, s, t)
    s.requires_grad_(False)
    t.requires_grad_(False)
    data, _ = calibrate(s, t, rows[:14], rows[14:], {}, args, signals=CHANNELS)
    sl, tl = [mapped(data, r, "cpu") for r in ("student", "teacher")]
    val = rows[14:18]
    vocab = torch.arange(64)
    gradients(s, t, data, val, [1, 2], vocab, vocab[:16], tmp, lambda *a: None, "cpu")
    with ExitStack() as stack:
        params = {
            (i, k): p
            for i, b in enumerate(blocks(s))
            for k, p in stack.enter_context(matrices(b)).items()
        }
        coords = sample_coordinates(params, 100000, 1)
        samples = [response(s, t, sl, tl, r, vocab, params, coords) for r in val]
    from probe_noise import analyze

    analyze(samples, [len(r["ids"]) - r["start"] for r in val], "cpu", 2, 3, tmp)
    assert "01/block" in json.loads((tmp / "noise.json").read_text())
    totals = gram_groups(samples, "cpu")
    for line in (tmp / "C.jsonl").read_text().splitlines():
        old = json.loads(line)
        g = totals[old["block"], old["group"]]
        lengths = torch.tensor(
            [len(r["ids"]) - r["start"] for r in val], dtype=torch.float64
        )
        new = stats(g, lengths, torch.tensor([[0, 2, 1, 3]]), [2])
        torch.testing.assert_close(
            torch.tensor(new["pooled"]["norm"]),
            torch.tensor(old["combined"]["norm"]),
            atol=1e-5,
            rtol=1e-4,
        )
        for q, x in zip(old["labels"], old["stability"]):
            if x is not None:
                assert abs(new["objectives"][q]["batches"][2]["mean"] - x) < 1e-4
    assert all(not p.requires_grad and p.grad is None for p in s.parameters())


class NoiseTest(unittest.TestCase):
    def test_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            verify(Path(tmp))

    def test_noise(self):
        lengths = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
        g = lengths.outer(lengths)
        self.assertAlmostEqual(noise(g, lengths)["gns"], 0)
        self.assertIsNone(noise(torch.eye(4, dtype=torch.float64), lengths)["gns"])
        x = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
        v = noise(x.outer(x), torch.ones_like(x))
        self.assertAlmostEqual(v["noise"], 5 / 3)
        self.assertAlmostEqual(v["signal"], 70 / 12)
        self.assertAlmostEqual(paired(g, torch.arange(4)[None], 2)["mean"], 1)
        self.assertIsNone(paired(g * 0, torch.arange(4)[None], 1))

    def test_sampling(self):
        p = {"p": torch.ones(300)}
        idx = sample_coordinates(p, 31, 9)["p"]
        assert len(idx.unique()) == 31
        torch.testing.assert_close(idx, sample_coordinates(p, 31, 9)["p"])
