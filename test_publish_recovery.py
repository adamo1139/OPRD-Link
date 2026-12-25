import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from publish_recovery import FILES, WEIGHTS, remove_weights, verify_remote


class RecoveryUploadTest(unittest.TestCase):
    def test_hashes_and_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            step = root / "rolling" / "step_00090"
            step.mkdir(parents=True)
            latest = step.parent / "latest"
            latest.symlink_to(step.name)
            (step / "checkpoint_complete").touch()
            entries = []
            for name in (*FILES, "README.md"):
                (step / name).write_bytes(b"abc")
                entries.append(
                    SimpleNamespace(
                        rfilename=name,
                        lfs=None,
                        blob_id=hashlib.sha1(b"blob 3\0abc").hexdigest(),
                    )
                )
            digest = hashlib.sha256(b"abc").hexdigest()
            entries[0].lfs = SimpleNamespace(sha256=digest)
            remote = SimpleNamespace(private=False, siblings=entries)
            verify_remote(remote, step, digest, "abc")
            with self.assertRaises(ValueError):
                verify_remote(remote, step, "wrong", "abc")
            with self.assertRaises(ValueError):
                verify_remote(remote, step, digest, "other")
            remove_weights(step, "wrong")
            self.assertTrue((latest / WEIGHTS).exists())
            remove_weights(step, digest)
            self.assertFalse(latest.is_symlink())
            self.assertFalse((step / WEIGHTS).exists())
            self.assertTrue((step / "config.json").exists())

    def test_existing_recovery_without_local_weights(self):
        import json
        from unittest.mock import patch
        from publish_recovery import publish

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "step_00090"
            (root / "hf_verified.json").write_text(
                json.dumps(
                    dict(
                        url="https://huggingface.co/org/repo/tree/rev", sha256="digest"
                    )
                )
            )
            with (
                patch("publish_recovery.HfApi") as api,
                patch("publish_recovery.verify_remote") as verify,
            ):
                self.assertEqual(
                    publish(folder, root, "org/repo", "card", True), "digest"
                )
                api.return_value.model_info.assert_called_once_with(
                    "org/repo", revision="rev", files_metadata=True
                )
                verify.assert_called_once()
                api.return_value.create_commit.assert_not_called()
                with self.assertRaises(ValueError):
                    publish(folder, root, "org/wrong", "card", True)
