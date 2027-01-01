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
