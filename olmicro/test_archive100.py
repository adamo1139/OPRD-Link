import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace as NS
import archive100 as mod


class ArchiveTest(unittest.TestCase):
    def test_select_d38(self):
        import archive_d38 as d

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "runs/cpt-d38-train-20261229-150000"
            folder = run / "rolling/step_00850"
            folder.mkdir(parents=True)
            (folder / mod.WEIGHT).touch()
            (run / "args.json").write_text(
                json.dumps(
                    dict(
                        pair=mod.PAIR,
                        length=2048,
                        objective="full_cpt",
                        lr=1e-5,
                        batch=64,
                        dataset=dict(dataset=d.DATASET, revision=d.REV),
                        source="/runs/teacher-io-d37-train-20261229-022508/step_02130",
                    )
                )
            )
            (run / "metrics.jsonl").write_text(
                json.dumps(dict(step=850, targets=111411200))
            )
            with self.assertRaises(ValueError):
                d.select(root)
            (folder / "checkpoint_complete").touch()
            self.assertEqual(d.select(root), folder)

    def test_verify_before_delete(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(mod, "HASHES", {}):
            root = Path(tmp)
            weights = []
            for label, (name, nll) in mod.RUNS.items():
                run = root / "runs" / name
                folder = run / "step_00100"
                folder.mkdir(parents=True)
                (folder / "checkpoint_complete").touch()
                weights.append(folder / mod.WEIGHT)
                weights[-1].write_bytes(label.encode())
                (run / "args.json").write_text(
                    json.dumps(
                        dict(
                            pair=mod.PAIR,
                            steps=100,
                            smoke=False,
                            normalized=label == "D33",
                            batch=64,
                            lr=1e-5,
                        )
                    )
                )
                (run / "metrics.jsonl").write_text(
                    json.dumps(dict(step=100, eval_nll=nll))
                )
            remote = {}

            def commit(repo_id, operations, **kwargs):
                entries = []
                for op in operations:
                    data = op.path_or_fileobj
                    if not isinstance(data, bytes):
                        data = Path(data).read_bytes()
                    entries.append(
                        NS(
                            rfilename=op.path_in_repo,
                            lfs=NS(sha256=hashlib.sha256(data).hexdigest()),
                        )
                    )
                remote[repo_id] = entries
                return NS(oid="abc")

            def info(repo, **kwargs):
                return NS(sha="abc", private=False, siblings=remote.get(repo, []))

            api = NS(
                create_repo=lambda *args, **kw: None,
                model_info=info,
                create_commit=commit,
            )
            with (
                patch.object(mod, "verify", side_effect=[None, ValueError("mismatch")]),
                self.assertRaises(ValueError),
            ):
                mod.archive(api, root)
            self.assertTrue(all(w.exists() for w in weights))
            mod.archive(api, root)
            mod.archive(api, root)
            self.assertFalse(any(w.exists() for w in weights))
