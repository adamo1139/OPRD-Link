import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from safetensors.torch import save_file
import night48


class TestNight(unittest.TestCase):
    def test_scale_and_se(self):
        g = {"top16": {"all": {"norm": 2}}, "delta": {"all": {"norm": 4}}}
        self.assertEqual(night48.scale({"0": {"grad": g}}, "delta"), 0.25)
        self.assertEqual(night48.paired([1, 2], [2, 3]), {"delta": -1, "se": 0})

    @patch.object(night48, "GIB", 1)
    def test_clean(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            run = root / "runs/link-d46-train-20261230-100000"
            old = run / "rolling/step_00050"
            final = run / "step_00100"
            for folder in (old, final):
                folder.mkdir(parents=True)
                save_file({"x": torch.ones(2)}, folder / "model.safetensors")
            (run / "args.json").write_text('{"steps":100,"smoke":false}')
            (old / "checkpoint_complete").touch()
            (old.parent / "latest").symlink_to(old.name)
            night48.clean(root)
            self.assertTrue((old / "model.safetensors").exists())
            (final / "checkpoint_complete").touch()
            night48.clean(root)
            self.assertFalse((old / "model.safetensors").exists())
            self.assertTrue((final / "model.safetensors").exists())
            night48.clean(root)
