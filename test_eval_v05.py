import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import download_v05 as d
import cleanup_v05 as c


class DownloadTest(unittest.TestCase):
    def test_pinned_download_and_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rev = "f" * 40
            digest = hashlib.sha256(b"abc").hexdigest()
            for mode in d.MODES:
                run = root / "runs" / f"link-v05-{mode}-200"
                run.mkdir(parents=True)
                url = f"https://huggingface.co/RockTheBoat/poziomka-instruct-OPRD-Link-v05-{mode}-200/tree/{rev}"
                (run / "published.json").write_text(
                    json.dumps(dict(url=url, sha256=digest))
                )
            files = [
                SimpleNamespace(rfilename=f, size=3, lfs=SimpleNamespace(sha256=digest))
                for f in (*d.FILES, "README.md")
            ]

            def fetch(local_dir, revision, allow_patterns, **kw):
                self.assertEqual(revision, rev)
                for name in allow_patterns:
                    (local_dir / name).write_bytes(b"abc")

            with (
                patch.object(d, "HfApi") as api,
                patch.object(d, "snapshot_download", side_effect=fetch) as dl,
                patch.object(d.shutil, "disk_usage") as disk,
            ):
                api.return_value.model_info.return_value = SimpleNamespace(
                    sha=rev, siblings=files, private=False
                )
                disk.return_value.free = d.GIB
                with self.assertRaises(SystemExit):
                    d.download(root)
                dl.assert_not_called()
                disk.return_value.free = 46 * d.GIB
                d.download(root)
                self.assertEqual(len(list(root.rglob(".ready"))), 5)
                d.download(root)
                self.assertEqual(
                    sum(
                        d.WEIGHTS in c.kwargs["allow_patterns"]
                        for c in dl.call_args_list
                    ),
                    5,
                )
                path = root / "eval-v05" / "var"
                (path / d.WEIGHTS).write_bytes(b"bad")
                with self.assertRaises(ValueError):
                    d.download(root)
                self.assertFalse((path / ".ready").exists())
                with patch.object(c, "HfApi", api):
                    with self.assertRaises(ValueError):
                        c.cleanup(root)
                    self.assertEqual(len(list(root.rglob(d.WEIGHTS))), 5)
                    (path / d.WEIGHTS).write_bytes(b"abc")
                    c.cleanup(root)
                    c.cleanup(root)
                    cov = root / "eval-v05" / "cov"
                    self.assertEqual(list(root.rglob(d.WEIGHTS)), [cov / d.WEIGHTS])
                    self.assertEqual(list(root.rglob(".ready")), [cov / ".ready"])
                    self.assertEqual(len(list(root.rglob("published.json"))), 5)
