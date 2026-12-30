import tempfile
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from prepare import digest
import archive_d48 as d


class ArchiveTest(unittest.TestCase):
    def test_last_upload_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            run = root / "runs" / d.RUN
            summary = dict(references=dict(student=dict(nll=2.207)))
            weights = []
            for mode in d.MODES:
                folder = run / mode / "step_00200"
                folder.mkdir(parents=True)
                weights.append(folder / d.WEIGHT)
                weights[-1].write_bytes(mode.encode())
                (folder / "checkpoint_complete").touch()
                (folder.parent / "args.json").write_text(
                    json.dumps(
                        dict(
                            pair=d.LATE_PAIR,
                            objective="d48_" + mode,
                            steps=200,
                            smoke=False,
                            batch=64,
                            lr=5e-6,
                        )
                    )
                )
                summary[mode] = dict(step=200, nll=2.21)
            (run / "summary.json").write_text(json.dumps(summary))
            verified = [(w, digest(w)) for w in weights]
            with patch.object(
                d,
                "publish_export",
                side_effect=verified[:-1] + [ValueError("remote mismatch")],
            ):
                with self.assertRaisesRegex(ValueError, "remote mismatch"):
                    d.archive(None, root)
            self.assertTrue(all(w.exists() for w in weights))
            with patch.object(d, "publish_export", side_effect=verified):
                d.archive(None, root)
            self.assertFalse(any(w.exists() for w in weights))
            self.assertTrue((run / "summary.json").exists())
