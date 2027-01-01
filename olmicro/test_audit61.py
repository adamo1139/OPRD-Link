from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch
import audit61


class Audit(unittest.TestCase):
    def test_select(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "runs/night-d60-20270101-120000"
            for step in (400, 500, 600):
                directory = run / f"channels/rolling/step_{step:05d}"
                directory.mkdir(parents=True)
                (directory / "model.safetensors").write_bytes(b"test")
                if step != 600:
                    (directory / "checkpoint_complete").touch()
            (run / "channels/args.json").touch()
            self.assertEqual(
                audit61.select(root), (run, run / "channels/rolling/step_00500")
            )

    def test_rotation(self):
        x = torch.randn(2, 64, 8)
        y = x.flip(-1)
        rep = audit61.geometry(x, y, torch.eye(8).repeat(2, 1, 1))
        for v in (rep["ucka"].diag(), rep["cos_after"], rep["student_variance"]):
            torch.testing.assert_close(v, torch.ones_like(v))
        self.assertLess(rep["cos_before"].mean(), 0.8)

    def test_live(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = """import night48,sys
from pathlib import Path
sys.exit(night48.live_run([sys.executable,'-c','import sys;print(123);print(456,file=sys.stderr);sys.exit(3)'],Path(sys.argv[1])))"""
            path = Path(tmp) / "run.log"
            p = subprocess.run(
                [sys.executable, "-c", code, str(path)],
                cwd=Path(__file__).parent,
                capture_output=True,
            )
            self.assertEqual(p.returncode, 3)
            self.assertEqual(p.stdout, b"123\n456\n")
            self.assertEqual(p.stdout, path.read_bytes())
