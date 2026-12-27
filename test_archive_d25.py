import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from archive_d25 import RUN, FILES, archive


class D25UploadTest(unittest.TestCase):
    def test_only_measured_steps(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            run = root / RUN
            run.mkdir()
            (run / "args.json").write_text(
                json.dumps(
                    dict(
                        objective="link-v4",
                        steps=1000,
                        geometry_only="geo_var",
                        student="base",
                        balance_gradients=True,
                        balance_shares=[0.5, 0, 0.5],
                        power_weight=0,
                        global_batch_size=64,
                        replay_batch=8,
                        lr=1e-5,
                        warmup_steps=5,
                        warm_start=False,
                    )
                )
            )
            (run / "metrics.jsonl").write_text(
                "\n".join(
                    json.dumps(dict(step=i, eval=True, fixed_nll=0.7))
                    for i in [500, 1000]
                )
            )
            for name in ["step_00500", "step_01000", "rolling/step_00950"]:
                folder = run / name
                folder.mkdir(parents=True)
                for f in (*FILES, "checkpoint_complete"):
                    (folder / f).touch()
            with patch("archive_d25.publish") as pub:
                archive(root, True)
                self.assertEqual(
                    [c.args[0].name for c in pub.call_args_list],
                    ["step_00500", "step_01000"],
                )
                self.assertEqual(
                    len({c.kwargs["receipt"] for c in pub.call_args_list}), 2
                )
                self.assertEqual(len(list(run.rglob("model.safetensors"))), 3)
                pub.reset_mock()
                (run / "step_01000/checkpoint_complete").unlink()
                with self.assertRaises(ValueError):
                    archive(root, True)
                pub.assert_not_called()
