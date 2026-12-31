import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import archive_d50 as a
import archive_d57 as d
from prepare import digest


class Archive57(unittest.TestCase):
    def test_selection_and_timed_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "datadecide-300m"
            runs = root / "runs"
            pending = runs / "link06-d57-channels-20261231-181212/rolling/step_00100"
            pending.mkdir(parents=True)
            (pending / a.WEIGHT).touch()
            finals = []
            for name, objective, steps in (
                (
                    "channels-wide1024-d53-e-20261231-015926",
                    "d53_ablation_wide1024",
                    50,
                ),
                (d.LONG, "link06_d55-c", 5265),
                ("link06-d57-b-20261231-175122", "link06_d57-b", 200),
            ):
                run = runs / name
                folder = run / f"step_{steps:05d}"
                folder.mkdir(parents=True)
                (folder / "checkpoint_complete").touch()
                weight = folder / a.WEIGHT
                weight.write_bytes(b"final")
                finals.append((weight, digest(weight)))
                (run / "summary.json").write_text(json.dumps(dict(step=steps)))
                (run / "args.json").write_text(
                    json.dumps(
                        dict(
                            objective=objective,
                            pair=a.dd.LATE_PAIR,
                            batch=64,
                            lr=2e-5,
                            steps=10000 if name == d.LONG else steps,
                            budget_seconds=28800,
                            smoke=False,
                        )
                    )
                )
                (run / "metrics.jsonl").write_text(
                    json.dumps(
                        dict(
                            step=steps,
                            time_limit_reached=name == d.LONG,
                            dolma_nll=2.36,
                        )
                    )
                )
            best = runs / d.LONG / "best/step_00100"
            best.mkdir(parents=True)
            rolling = runs / d.LONG / "rolling/step_05200"
            rolling.mkdir(parents=True)
            (rolling / a.WEIGHT).write_bytes(b"rolling")
            kwargs = dict(select=d.jobs, timed_run=d.LONG)
            with (
                patch.object(
                    a.dd,
                    "verified",
                    return_value={
                        "teacher/config.json": "a",
                        "teacher/tokenizer.json": "b",
                    },
                ),
                patch.object(a, "publish_export", side_effect=finals) as upload,
            ):
                a.archive(None, root, preview=True, **kwargs)
                upload.assert_not_called()
                self.assertTrue(rolling.exists())
                with self.assertRaises(ValueError):
                    a.archive(None, root, select=d.jobs)
                a.archive(None, root, **kwargs)
                self.assertEqual(
                    [x.args[1] for x in upload.call_args_list],
                    [w.parent for w, _ in finals],
                )
                self.assertFalse(rolling.exists())
                self.assertTrue(best.exists())
                self.assertTrue((pending / a.WEIGHT).exists())
