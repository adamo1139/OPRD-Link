import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from archive_d26 import D25, FILES, RUN, WEIGHTS, archive


class ArchiveTest(unittest.TestCase):
    @patch("archive_d26.publish")
    def test_cleanup_requires_verification(self, publish):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            final = root / RUN / "step_00150"
            smoke = root / "d26-smoke-20261227-160000" / "step_00003"
            rolling = root / D25 / "rolling" / "step_00950"
            for folder in (final, smoke, rolling):
                folder.mkdir(parents=True)
                for name in (*FILES, "checkpoint_complete"):
                    (folder / name).touch()
            for folder, steps in [(final, 150), (smoke, 3)]:
                (folder.parent / "args.json").write_text(
                    json.dumps(
                        dict(
                            student="poziomka_instruct_eksperyment_bieg15_5214.",
                            steps=steps,
                            global_batch_size=64,
                            bank_capacity=2048,
                            similarity_temperature=0.1,
                            lr=5e-6,
                        )
                    )
                )
            latest = rolling.parent / "latest"
            latest.symlink_to(rolling.name)
            publish.side_effect = ValueError
            with self.assertRaises(ValueError):
                archive(root, root, True)
            self.assertEqual(len(list(root.rglob(WEIGHTS))), 3)
            publish.side_effect = None
            archive(root, root, False)
            self.assertEqual(len(list(root.rglob(WEIGHTS))), 3)
            archive(root, root, True)
            self.assertEqual(list(root.rglob(WEIGHTS)), [final / WEIGHTS])
            self.assertFalse(latest.is_symlink())
            self.assertTrue((final / "checkpoint_complete").exists())
