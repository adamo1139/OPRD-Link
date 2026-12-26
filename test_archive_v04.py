import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from archive_v04 import BASE, EQUAL, WEIGHTS, archive, discover
from geometry import file_hash


class ArchiveTest(unittest.TestCase):
    def test_selected_only_and_verification_required(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()

            def make(name, path):
                folder = root / name / path
                folder.mkdir(parents=True)
                (folder / WEIGHTS).write_bytes(b"model")
                (folder / "checkpoint_complete").touch()
                return folder

            first = make(BASE, "step_00100")
            parent = make(BASE, "rolling/step_00125")
            last = make(EQUAL, "step_00250")
            extra = make(EQUAL, "rolling/step_00225")
            keep = make("link-v04-other", "step_00100")
            for name in (BASE, EQUAL):
                eq = name == EQUAL
                (root / name / "args.json").write_text(
                    json.dumps(
                        dict(
                            objective="link-v4",
                            balance_gradients=True,
                            steps=250 if eq else 200,
                            equal_geometry=eq,
                            warm_start=eq,
                            student=str(parent if eq else root),
                        )
                    )
                )
            self.assertEqual(set(discover(root)), {first, parent, last, extra})
            with patch("archive_v04.publish", side_effect=ValueError("hash")):
                with self.assertRaises(ValueError):
                    archive(root, True, True)
            self.assertTrue((parent / WEIGHTS).exists())

            def upload(folder, base, repo, card, enabled, *, receipt):
                self.assertEqual(folder, last)
                self.assertTrue(repo.endswith("-equal-250"))
                self.assertEqual(base, root)
                receipt.write_text(repo)
                return file_hash(folder / WEIGHTS)

            with patch("archive_v04.publish", side_effect=upload) as call:
                archive(root, True, True)
                call.assert_called_once()
            for folder in (first, parent, last, extra):
                self.assertFalse((folder / WEIGHTS).exists())
                self.assertEqual((folder / "hf_verified.json").exists(), folder == last)
            self.assertTrue((keep / WEIGHTS).exists())
            restored = make(BASE, "step_00125")
            with self.assertRaises(FileNotFoundError):
                archive(root, True, True)
            self.assertTrue((restored / WEIGHTS).exists())
