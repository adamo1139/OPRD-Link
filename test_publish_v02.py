import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from publish_v02 import WEIGHTS, cleanup, file_hash, main


class PublishTest(unittest.TestCase):
    def test_cleanup(self):
        with tempfile.TemporaryDirectory() as root:
            run = Path(root).resolve()

            def make(name):
                folder = run / name
                folder.mkdir(parents=True)
                (folder / "checkpoint_complete").touch()
                path = folder / WEIGHTS
                path.write_bytes(b"weight")
                return path

            final = make("step_00100")
            roll = make("rolling/step_00100")
            older = make("step_00025")
            other = make("step_00101")
            (run / "rolling/latest").symlink_to(roll.parent)
            (run / "args.json").write_text(
                json.dumps(
                    dict(
                        objective="link-v2",
                        steps=100,
                        global_batch_size=64,
                        student="base",
                    )
                )
            )
            with (
                patch("publish_v02.RUN", run),
                patch("publish_v02.card"),
                patch("publish_v02.publish", side_effect=ValueError),
                patch("sys.argv", ["publish", "--publish", "--cleanup"]),
            ):
                with self.assertRaises(ValueError):
                    main()
            self.assertTrue(older.exists())
            digest = file_hash(final)
            roll.write_bytes(b"other")
            cleanup(run, digest)
            self.assertFalse(final.exists() or older.exists())
            self.assertTrue(other.exists() and roll.exists())

    def test_paired_rolling_only(self):
        import publish_v02 as pub

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp).resolve()
            (run / "args.json").write_text(
                json.dumps(
                    dict(
                        objective="link-v2",
                        steps=100,
                        global_batch_size=64,
                        student="Run15",
                    )
                )
            )
            for folder in (run / "step_00100", run / "rolling/step_00100"):
                folder.mkdir(parents=True)
                (folder / "checkpoint_complete").touch()
                (folder / WEIGHTS).write_bytes(b"same")
            final = run / "step_00100" / WEIGHTS
            roll = run / "rolling/step_00100" / WEIGHTS
            with (
                patch.object(pub, "PAIRED_RUN", run),
                patch.object(pub, "summary", return_value="## Training diagnostics"),
                patch.object(pub, "publish") as upload,
                patch(
                    "sys.argv", ["publish", "--nopca", "--publish", "--drop-rolling"]
                ),
            ):
                upload.side_effect = ValueError
                with self.assertRaises(ValueError):
                    main()
                self.assertTrue(roll.exists())
                upload.side_effect = None
                upload.return_value = file_hash(final)
                main()
                self.assertEqual(upload.call_args.args[2], pub.PAIRED_REPO)
                self.assertIn("1.64", upload.call_args.args[3])
                self.assertTrue(final.exists())
                self.assertFalse(roll.exists())
