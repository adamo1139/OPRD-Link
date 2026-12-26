import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import archive_d22 as a


class ArchiveTest(unittest.TestCase):
    def test_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            final = root / "sft" / "step_00313"
            pilot = root / "failed" / "rolling" / "step_00025"
            old = root / "sft" / "rolling" / "step_00300"
            for d in (final, pilot, old):
                d.mkdir(parents=True)
                (d / a.WEIGHTS).write_bytes(b"test")
                (d / "checkpoint_complete").touch()
            with (
                patch.multiple(a, SFT=final.parent, FAILED=pilot.parent.parent),
                patch.object(a, "enough", side_effect=[False, False, True]),
            ):
                a.cleanup(a.file_hash(final / a.WEIGHTS))
            self.assertFalse((final / a.WEIGHTS).exists())
            self.assertFalse((pilot / a.WEIGHTS).exists())
            self.assertTrue((old / a.WEIGHTS).exists())

    def test_failure_blocks_cleanup(self):
        import json

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "args.json").write_text(
                json.dumps(
                    dict(
                        smoke=False,
                        dataset={"train": {"count": 20000}},
                        global_batch_size=64,
                        student=str(a.WC / "step_01000"),
                    )
                )
            )
            with (
                patch.object(a, "SFT", root),
                patch("sys.argv", ["archive", "--publish", "--cleanup"]),
                patch("subprocess.check_output", return_value=""),
                patch.object(a, "publish", side_effect=ValueError("remote")),
                patch.object(a, "cleanup") as cleanup,
            ):
                with self.assertRaisesRegex(ValueError, "remote"):
                    a.main()
                cleanup.assert_not_called()
