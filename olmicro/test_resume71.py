import json
from pathlib import Path
import tempfile
import unittest
import resume71


class Resume71Test(unittest.TestCase):
    def test_selects_only_complete_checkpoints_and_tracks_origin(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "runs/night-d71-20270101-190000/channels"
            original.mkdir(parents=True)
            (original / "args.json").write_text("{}")
            good = original / "rolling/step_00900"
            good.mkdir(parents=True)
            (good / "checkpoint_complete").touch()
            (good / "model.safetensors").touch()
            incomplete = original / "rolling/step_01000"
            incomplete.mkdir()
            (incomplete / "model.safetensors").touch()
            self.assertEqual(list(resume71.candidates(root)), [(good, 900)])
            resumed = root / "runs/d71-resume-20270101-200000"
            resumed.mkdir()
            (resumed / "args.json").write_text(json.dumps({"resume_d71": str(good)}))
            self.assertEqual(resume71.origin_run(resumed), original.parent)


if __name__ == "__main__":
    unittest.main()


class SevenGpuCommandTest(unittest.TestCase):
    def test_command_preserves_seen_sequences_and_targets(self):
        import os
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "datadecide-300m-38750"
            run = root / "runs/night-d71-20270101-190000"
            folder = run / "channels"
            ckpt = folder / "rolling/step_00900"
            ckpt.mkdir(parents=True)
            (ckpt / "checkpoint_complete").touch()
            (ckpt / "model.safetensors").touch()
            (folder / "args.json").write_text(
                json.dumps({"steps": 2000, "objective": "link06_d57-channels"})
            )
            (folder / "metrics.jsonl").write_text(
                json.dumps({"step": 900, "targets": 12345, "sequences": 57600}) + "\n"
            )
            calibration = run / "calibration"
            calibration.mkdir()
            (calibration / "components.pt").touch()
            (run / "audit").mkdir()
            (run / "audit/report.json").write_text(
                json.dumps({"source": str(calibration), "adapter_sha256": "x"})
            )
            commands = []
            with (
                patch.dict(
                    os.environ,
                    {"OL_ROOT": str(root), "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6"},
                ),
                patch("sys.argv", ["resume71.py"]),
                patch(
                    "resume71.live_run",
                    side_effect=lambda cmd, path: commands.append(cmd) or 0,
                ),
            ):
                resume71.main()
            cmd = commands[0]
            self.assertIn("--nproc-per-node=7", cmd)
            for key, value in {
                "--batch": "56",
                "--sequences": "119200",
                "--resume-sequences": "57600",
                "--resume-step": "900",
                "--resume-targets": "12345",
            }.items():
                self.assertEqual(cmd[cmd.index(key) + 1], value)
