import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import archive_d28 as d
from sft_roles import add_user_targets


class D30(unittest.TestCase):
    def test_mask(self):
        tok = Mock()
        tok.convert_tokens_to_ids.side_effect = {"<|im_start|>": 3, "<|im_end|>": 4}.get
        tok.encode.return_value = [3, 7]
        row = dict(
            id="a",
            ids=[3, 8, 2, 4, 3, 7, 9, 4, 3, 6, 1, 4, 3, 7, 5, 5, 4, 3, 6, 9, 4],
            targets=[10, 11, 19, 20],
        )
        self.assertEqual(add_user_targets([row], tok), 5)
        self.assertEqual(row["targets"], [6, 7, 10, 11, 14, 15, 16, 19, 20])
        with self.assertRaises(ValueError):
            add_user_targets([row], tok)

    def test_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            run = root / d.RUN
            final = run / "step_00313"
            rolling = run / "rolling/step_00300"
            for folder in (final, rolling):
                folder.mkdir(parents=True)
                (folder / d.WEIGHTS).write_bytes(b"weights")
                (folder / "checkpoint_complete").touch()
            a = dict(
                student="/models/poziomka_instruct_eksperyment_bieg15_5214.",
                objective="sft",
                parallel="pp8",
                smoke=False,
                global_batch_size=64,
                lr=1e-5,
                warmup_steps=5,
                dataset=dict(
                    limit=2048,
                    train=dict(sha256=d.DIGEST["train"]),
                    val=dict(sha256=d.DIGEST["val"]),
                ),
            )
            (run / "args.json").write_text(json.dumps(a))
            (run / "metrics.jsonl").write_text(
                json.dumps(dict(step=313, eval=True, loss=0.60848311))
            )
            with patch.object(d, "publish", side_effect=ValueError("verification")):
                with self.assertRaisesRegex(ValueError, "verification"):
                    d.archive(root, True)
            from geometry import file_hash

            with patch.object(d, "publish", return_value=file_hash(final / d.WEIGHTS)):
                d.archive(root, False)
                for folder in (final, rolling):
                    self.assertTrue((folder / d.WEIGHTS).exists())
                d.archive(root, True)
                for folder in (final, rolling):
                    self.assertFalse((folder / d.WEIGHTS).exists())
