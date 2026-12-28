import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from archive_d27 import RUN, WEIGHTS, archive, d26
from geometry import file_hash


class ArchiveTest(unittest.TestCase):
    @patch("archive_d27.publish")
    def test_verify_both_before_removal(self, pub):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            run = root / RUN
            final = run / "step_00313"
            rolling = run / "rolling" / "step_00300"
            parent = root / d26.RUN / "step_00150"
            for folder in (final, rolling, parent):
                folder.mkdir(parents=True)
                (folder / WEIGHTS).write_bytes(b"test")
                (folder / "checkpoint_complete").touch()
            (parent / "hf_verified.json").touch()
            (parent.parent / "args.json").write_text(
                json.dumps(dict(student="poziomka_instruct_eksperyment_bieg15_5214."))
            )
            (run / "args.json").write_text(
                json.dumps(
                    dict(
                        student=str(parent),
                        objective="sft",
                        parallel="pp8",
                        smoke=False,
                        global_batch_size=64,
                        lr=1e-5,
                        warmup_steps=5,
                        dataset=dict(train=dict(count=20000), val=dict(count=128)),
                    )
                )
            )
            (run / "metrics.jsonl").write_text(
                '{"eval":true,"step":313,"loss":0.60907144}'
            )
            digest = file_hash(final / WEIGHTS)
            pub.side_effect = [digest, ValueError()]
            with self.assertRaises(ValueError):
                archive(root, root, True)
            self.assertEqual(len(list(root.rglob(WEIGHTS))), 3)
            pub.side_effect = None
            pub.return_value = digest
            archive(root, root, False)
            self.assertEqual(len(list(root.rglob(WEIGHTS))), 3)
            archive(root, root, True)
            self.assertEqual(list(root.rglob(WEIGHTS)), [])
            self.assertTrue((run / "metrics.jsonl").exists())
