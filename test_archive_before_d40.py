import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import archive_before_d40 as mod


class ArchiveTest(unittest.TestCase):
    def test_only_clean_after_all_three_verified(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            cov = root / "eval-v05/cov"
            jobs = [root / "runs" / item[0] for item in mod.TARGETS]
            for folder in jobs + [cov]:
                folder.mkdir(parents=True)
                (folder / mod.WEIGHTS).write_bytes(folder.name.encode())
                (folder / "README.md").write_text("card")
            for folder in jobs:
                (folder / "checkpoint_complete").touch()
            (cov / ".ready").touch()

            def publish(folder, *args, receipt):
                receipt.touch()
                return mod.file_hash(folder / mod.WEIGHTS)

            plan = (
                cov,
                None,
                SimpleNamespace(sha="rev"),
                mod.file_hash(cov / mod.WEIGHTS),
                [],
                0,
            )
            with (
                patch.object(mod, "publish", side_effect=publish),
                patch("download_v05.plan", return_value=plan),
            ):
                with (
                    patch.object(
                        mod, "verify_remote", side_effect=ValueError("remote mismatch")
                    ),
                    self.assertRaises(ValueError),
                ):
                    mod.archive(root, root)
                self.assertTrue(all((f / mod.WEIGHTS).exists() for f in jobs + [cov]))
                with patch.object(mod, "verify_remote"):
                    mod.archive(root, root)
                self.assertFalse(any((f / mod.WEIGHTS).exists() for f in jobs + [cov]))
                self.assertTrue(all((f / "hf_verified.json").exists() for f in jobs))
                self.assertFalse((cov / ".ready").exists())
