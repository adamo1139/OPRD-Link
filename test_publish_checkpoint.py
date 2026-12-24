import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file
from publish_checkpoint import FILES, verify


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.export = self.root / "step_00050"
        self.export.mkdir()
        for name in (*FILES, "checkpoint_complete"):
            (self.export / name).touch()
        self.weights = {
            name: torch.ones(3, dtype=torch.bfloat16)
            for name in (
                "model.word_embeddings.weight",
                "model.norm.weight",
                "lm_head.weight",
            )
        }
        self.weights["model.layers.1.mlp.gate.weight"] = torch.ones(2, 3)
        save_file(self.weights, str(self.root / "model-00001-of-00001.safetensors"))

    def check(self):
        save_file(self.weights, str(self.export / "model.safetensors"))
        verify(self.export, self.root)

    def test_bailing(self):
        self.check()

    def test_missing_embedding(self):
        del self.weights["model.word_embeddings.weight"]
        with self.assertRaisesRegex(ValueError, "word_embeddings"):
            self.check()

    def test_shape(self):
        self.weights["lm_head.weight"] = torch.ones(4, dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "lm_head"):
            self.check()

    def test_router_dtype(self):
        self.weights["model.layers.1.mlp.gate.weight"] = torch.ones(
            2, 3, dtype=torch.bfloat16
        )
        with self.assertRaisesRegex(ValueError, "dtype"):
            self.check()
