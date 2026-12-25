import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from paired_basis import Cross
from test_link import fixture
from calibration import calibrate
from geometry import load_link
from teacher_server import score
from features import capture
from link_v2 import components


class PairedTest(unittest.TestCase):
    def test_stream(self):
        x, y = torch.randn(3, 60, 8), torch.randn(60, 12)
        cross = Cross(3, 8, 12, "cpu")
        for a, b in zip(x.split(13, 1), y.split(13)):
            cross.update(a, b)
        target = (x - x.mean(1, keepdim=True)).mT @ (y - y.mean(0))
        torch.testing.assert_close(cross.cross, target)
        basis = cross.finish(4)[0]["basis"]
        u = torch.linalg.svd(target, full_matrices=False).U[:, :, :4]
        torch.testing.assert_close(basis @ basis.mT, u @ u.mT, atol=2e-5, rtol=2e-5)

    def test_training(self):
        with tempfile.TemporaryDirectory() as root:
            s, t, _, _, rows, args, _ = fixture(root)
            with patch("calibration.Covariance", side_effect=AssertionError):
                data, stats = calibrate(
                    s,
                    t,
                    rows[:14],
                    rows[14:],
                    {},
                    args,
                    signals=("hidden", "attention", "ffn"),
                    paired=True,
                )
            self.assertEqual(stats["projection"], "paired-cross-svd")
            path = Path(root) / "components.pt"
            torch.save(data, path)
            sl, tl = [
                load_link(path, r, "cpu", components=True)
                for r in ("student", "teacher")
            ]
            mb = rows[:2]
            score(t, tl, mb, "cpu", 32, True)
            s.offset = 0
            args.hidden_weight, args.attention_weight, args.ffn_weight = 8.0, 6.0, 25.0
            h, aux, *_ = capture(s, mb, "cpu", components=True)
            loss, _ = components(s, h, aux, mb, sl, args, "cpu")
            loss.backward()
            self.assertGreater(s.get_input_embeddings().weight.grad.norm(), 0)
