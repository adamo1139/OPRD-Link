import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from safetensors.torch import save_file
import night48
import clean_rolling


class TestNight(unittest.TestCase):
    def test_scale_and_se(self):
        g = {"top16": {"all": {"norm": 2}}, "delta": {"all": {"norm": 4}}}
        self.assertEqual(night48.scale({"0": {"grad": g}}, "delta"), 0.25)
        self.assertEqual(night48.paired([1, 2], [2, 3]), {"delta": -1, "se": 0})

    @patch.object(clean_rolling, "GIB", 1)
    def test_clean(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            run = root / "runs/link-d46-train-20261230-100000"
            old = run / "rolling/step_00050"
            final = run / "step_00100"
            for folder in (old, final):
                folder.mkdir(parents=True)
                save_file({"x": torch.ones(2)}, folder / "model.safetensors")
            (run / "args.json").write_text('{"steps":100,"smoke":false}')
            (old / "checkpoint_complete").touch()
            (old.parent / "latest").symlink_to(old.name)
            clean_rolling.clean(root)
            self.assertTrue((old / "model.safetensors").exists())
            (final / "checkpoint_complete").touch()
            clean_rolling.clean(root)
            self.assertFalse((old / "model.safetensors").exists())
            self.assertTrue((final / "model.safetensors").exists())
            clean_rolling.clean(root)

    def test_queue(self):
        self.queue(False)

    def test_datadecide(self):
        self.queue(True)

    def test_reuse(self):
        self.queue(True, True)

    def test_d51_queue(self):
        self.queue(True, d51=True)

    def test_d51_gate(self):
        import d51
        import os
        from types import SimpleNamespace

        for delta, count in [(-0.005, 2), (-0.001, 1), (0.001, 1)]:
            summary = dict(
                channels=dict(step=200, vs_student=dict(delta=delta, se=0.001))
            )
            with (
                tempfile.TemporaryDirectory() as tmp,
                patch.dict(os.environ, OL_ROOT=tmp),
                patch(
                    "d51.shutil.disk_usage",
                    return_value=SimpleNamespace(free=12 * 2**30),
                ),
                patch("d51.subprocess.run") as prep,
                patch("d51.run", return_value=summary) as train,
            ):
                d51.main()
                self.assertEqual(prep.call_count, count)
                self.assertEqual(train.call_count, count)
                self.assertEqual(
                    [Path(c.args[0][-1]).name for c in prep.call_args_list],
                    ["datadecide-300m-38750", "datadecide-300m-31250"][:count],
                )

    def queue(self, dd, reuse=False, d51=False):
        import json
        import os
        from types import SimpleNamespace

        modes = ["delta", "direct", "pca", "channels", "control"]
        seen = []

        def execute(cmd, **kwargs):
            folder = Path(cmd[cmd.index("--out") + 1])
            folder.mkdir()
            seen.append(folder.name)
            if d51:
                from torch.distributed.run import get_args_parser

                self.assertEqual(
                    get_args_parser().parse_args(cmd[3:]).training_script_args, cmd[6:]
                )
                if folder.name == "channels":
                    self.assertIn("--d51", cmd)
                    for key, value in [
                        ("--lr", "2e-5"),
                        ("--sequences", "12800"),
                        ("--rolling-every", "50"),
                    ]:
                        self.assertEqual(cmd[cmd.index(key) + 1], value)
            if folder.name == "calibration":
                self.assertIn("--calibrate-only", cmd)
                self.assertIn("--datadecide", cmd)
                return SimpleNamespace(returncode=0)
            if folder.name == "audit":
                from torch.distributed.run import get_args_parser

                parsed = get_args_parser().parse_args(cmd[3:])
                self.assertEqual(
                    parsed.training_script_args, cmd[cmd.index("d47.py") + 1 :]
                )
                self.assertEqual("--calibration-source" in cmd, dd)
                if reuse:
                    self.assertEqual(
                        cmd[cmd.index("--calibration-source") + 1], str(source)
                    )
                refs = {key: [1, 2] for key in ("student", "teacher", "merge", "ids")}
                (folder / "references.json").write_text(json.dumps(refs))
                keys = ["top16", *modes[:-1], "pca.attention"]

                def gradients(n):
                    return {k: {"all": {"norm": n}} for k in keys}

                audit = {
                    "0": {"grad": gradients(1)},
                    "1": {"grad": gradients(0), "loss": dict.fromkeys(keys, 0)},
                }
                (folder / "report.json").write_text(
                    json.dumps(
                        dict(mean_per_window=audit, source="d46", adapter_sha256="hash")
                    )
                )
            else:
                self.assertEqual("--datadecide" in cmd, dd)
                (folder / "args.json").write_text('{"dolma_eval_ids":[1,2]}')
                (folder / "metrics.jsonl").write_text(
                    '{"step":200,"dolma_nll":2,"dolma_ppl":7.39}'
                )
                (folder / "windows.jsonl").write_text(
                    "[1,2]" if folder.name == "control" else "[2,3]"
                )
                (folder / "step_00200").mkdir()
                (folder / "step_00200/checkpoint_complete").touch()
            return SimpleNamespace(returncode=0)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, OL_ROOT=tmp),
            patch("sys.argv", ["night48.py"] + (["--datadecide"] if dd else [])),
            patch("night48.subprocess.run", side_effect=execute),
            patch(
                "night48.shutil.disk_usage",
                return_value=SimpleNamespace(free=17 * 2**30),
            ),
        ):
            (Path(tmp) / "runs").mkdir()
            if reuse:
                import sys

                source = Path(tmp) / "runs/night-d49-test/calibration"
                source.mkdir(parents=True)
                for name in ("components.pt", "plans.json"):
                    (source / name).touch()
                (source / "args.json").write_text(
                    json.dumps(
                        dict(
                            datadecide=True,
                            calibrate_only=True,
                            calibration=4096,
                            sequences=12800,
                            world_size=8,
                        )
                    )
                )
                sys.argv.extend(["--reuse-calibration", str(source)])
            if d51:
                result = night48.run(True, d51=True)
                self.assertEqual(seen, ["calibration", "audit", "channels"])
                self.assertEqual(result["channels"]["weight"], 1)
                return
            night48.main()
            self.assertEqual(
                seen, (["calibration"] if dd and not reuse else []) + ["audit", *modes]
            )
            summary = night48.read(next(Path(tmp).glob("runs/*/summary.json")))
            for mode in modes[:-1]:
                self.assertEqual(summary[mode]["vs_control"], dict(delta=1, se=0))
