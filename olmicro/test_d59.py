import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import night48


class TestD59(unittest.TestCase):
    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "datadecide-300m-38750"
            calls = []

            def execute(cmd, **kwargs):
                if "datadecide.py" in cmd:
                    self.assertEqual(cmd[-1], str(root))
                    (root / "runs").mkdir(parents=True)
                    calls.append("prepare")
                    return
                folder = Path(cmd[cmd.index("--out") + 1])
                folder.mkdir()
                calls.append(folder.name)
                if folder.name == "calibration":
                    self.assertIn("--calibrate-only", cmd)
                    self.assertIn("--datadecide", cmd)
                elif folder.name == "audit":
                    src = folder.parent / "calibration"
                    self.assertEqual(
                        cmd[cmd.index("--calibration-source") + 1], str(src)
                    )
                    refs = dict(
                        ids=[1, 2], student=[3, 3], teacher=[2, 2], merge=[2.5, 2.5]
                    )
                    audit = {
                        "1": dict(
                            loss=dict(channels=0),
                            grad=dict(channels=dict(all=dict(norm=0))),
                        )
                    }
                    (folder / "references.json").write_text(json.dumps(refs))
                    (folder / "report.json").write_text(
                        json.dumps(
                            dict(
                                mean_per_window=audit,
                                source=str(src),
                                adapter_sha256="hash",
                            )
                        )
                    )
                else:
                    self.assertIn("--d51", cmd)
                    for key, value in {
                        "--link06": "d57-channels",
                        "--sequences": "64000",
                        "--lr": "5e-6",
                        "--batch": "64",
                        "--eval-every": "50",
                        "--rolling-every": "100",
                        "--geometry-weight": "1.0",
                    }.items():
                        self.assertEqual(cmd[cmd.index(key) + 1], value)
                    (folder / "args.json").write_text('{"dolma_eval_ids":[1,2]}')
                    (folder / "metrics.jsonl").write_text(
                        json.dumps(
                            dict(
                                step=1000,
                                dolma_nll=2.25,
                                dolma_ppl=9.49,
                                dolma_gap_closed_pct=75,
                                delta_vs_student=-0.001,
                            )
                        )
                    )
                    (folder / "windows.jsonl").write_text("[2.25,2.25]")
                    (folder / "step_01000").mkdir()
                    (folder / "step_01000/checkpoint_complete").touch()
                return SimpleNamespace(returncode=0)

            with (
                patch.dict(os.environ, OL_ROOT=str(root), DD_SIZE="300m-38750"),
                patch("sys.argv", ["night48.py", "--d59"]),
                patch("night48.subprocess.run", side_effect=execute),
                patch(
                    "night48.shutil.disk_usage",
                    return_value=SimpleNamespace(free=8 * 2**30),
                ),
            ):
                night48.main()
            self.assertEqual(calls, ["prepare", "calibration", "audit", "channels"])
            summary = night48.read(next(root.glob("runs/night-d59-*/summary.json")))
            self.assertEqual(summary["channels"]["vs_merge"]["delta"], -0.25)
