from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import hashlib
import late


class LatePairTest(unittest.TestCase):
    def test_pins(self):
        self.assertEqual(late.LATE_PAIR["teacher"], late.PAIR["teacher"])
        self.assertEqual(late.LATE_PAIR["student"]["tokens"], 948961280000)
        self.assertEqual(
            [k for k in late.HASHES if late.HASHES[k] != late.LATE_HASHES[k]],
            ["student/model.safetensors"],
        )
        for k, v in late.HASHES.items():
            if k.startswith("teacher/") and not k.endswith("safetensors"):
                self.assertEqual(v, late.LATE_HASHES[k.replace("teacher/", "student/")])

    def test_prepare(self):
        def fake(cmd, check):
            self.assertIn(late.LATE_PAIR["student"]["revision"], cmd[-3])
            Path(cmd[-1]).write_bytes(b"late")

        hashes = {
            "student/" + k: hashlib.sha256(v).hexdigest()
            for k, v in [("model.safetensors", b"late"), ("config.json", b"config")]
        }
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(late, "LATE_HASHES", hashes),
            patch.object(late.subprocess, "run", side_effect=fake) as run,
        ):
            root = Path(d)
            (root / "teacher").mkdir()
            (root / "teacher/config.json").write_bytes(b"config")
            late.prepare(root)
            late.prepare(root)
            self.assertEqual(run.call_count, 1)
            self.assertFalse((root / "student").exists())
            (root / late.DIRECTORY / "model.safetensors").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                late.prepare(root)
