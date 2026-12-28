import json
import tempfile
import unittest
from pathlib import Path

from check_weights import check_weights


class CheckWeightsTest(unittest.TestCase):
    def test_single(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            weights = root / "model.safetensors"
            weights.touch()
            with self.assertRaises(FileNotFoundError):
                check_weights(root)
            weights.write_bytes(b"x")
            self.assertEqual(check_weights(root), 1)

    def test_index(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            index = root / "model.safetensors.index.json"
            index.write_text('{"weight_map": {}}')
            with self.assertRaises(ValueError):
                check_weights(root)
            mapping = {
                "a": "one.safetensors",
                "b": "one.safetensors",
                "c": "two.safetensors",
            }
            index.write_text(json.dumps({"weight_map": mapping}))
            (root / mapping["a"]).write_bytes(b"x")
            with self.assertRaisesRegex(FileNotFoundError, "two.safetensors"):
                check_weights(root)
            (root / mapping["c"]).write_bytes(b"x")
            self.assertEqual(check_weights(root), 2)
