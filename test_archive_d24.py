import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from archive_d24 import RUNS, archive, WEIGHTS
from geometry import file_hash


class D25Test(unittest.TestCase):
    def test_all_verified_before_cleanup(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            folders = []
            for term, (stamp, *_) in RUNS.items():
                run = root / f"link-v04-{term}-sft50-{stamp}"
                folder = run / "step_00050"
                folder.mkdir(parents=True)
                folders.append(folder)
                (folder / WEIGHTS).write_text(term)
                (folder / "checkpoint_complete").touch()
                (run / "args.json").write_text(
                    json.dumps(
                        dict(
                            objective="link-v4",
                            steps=50,
                            geometry_only="geo_" + term,
                            balance_gradients=True,
                            balance_shares=[0.5, 0, 0.5],
                            power_weight=0,
                            global_batch_size=64,
                            replay_batch=8,
                            lr=5e-6,
                            student="run15",
                        )
                    )
                )
            with patch(
                "archive_d24.publish", side_effect=["a", "b", ValueError("remote")]
            ):
                with self.assertRaises(ValueError):
                    archive(root, True)
            self.assertTrue(all((f / WEIGHTS).exists() for f in folders))
            with patch(
                "archive_d24.publish",
                side_effect=[file_hash(f / WEIGHTS) for f in folders],
            ) as pub:
                archive(root, True)
                self.assertEqual(len({c.args[2] for c in pub.call_args_list}), 3)
            self.assertFalse(any((f / WEIGHTS).exists() for f in folders))

    def test_launcher(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "run_d25.sh").write_bytes(
                Path(__file__).with_name("run_d25.sh").read_bytes()
            )
            (root / "run_geometry.sh").write_bytes(
                Path(__file__).with_name("run_geometry.sh").read_bytes()
            )
            (root / "run_rig.sh").write_text("""echo "$@"
while [[ $1 != --steps ]]; do shift; done
printf -v out "%s/step_%05d" "$LINK_OUT" "$2"
mkdir -p "$out"
touch "$out/checkpoint_complete"
echo ok > "$out/model.safetensors"
""")
            for name in [
                "config.json",
                "model.safetensors",
                "adapter/white-v03.pt",
                "manifest.json",
                "train.jsonl",
                "val.jsonl",
            ]:
                p = root / name
                if name in ("config.json", "model.safetensors"):
                    p = (
                        root
                        / "models/poziomka_instruct_eksperyment_bieg15_5214."
                        / name
                    )
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("test")
            for mode, n in [("var1000", 1000), ("var", 50)]:
                result = subprocess.check_output(
                    ["bash", str(root / "run_d25.sh")]
                    if n == 1000
                    else ["bash", str(root / "run_geometry.sh"), mode],
                    env=dict(
                        os.environ,
                        LINK_ROOT=td,
                        LINK_ASSETS=td,
                        SFT_DATA=td,
                        LINK_PY="python",
                    ),
                    text=True,
                )
                self.assertIn(f"--steps {n} ", result)
                self.assertIn("--lr 1e-5 " if n == 1000 else "--lr 5e-6 ", result)
                self.assertIn("--geometry-only geo_var --power-weight 0", result)
                self.assertIn(
                    "--rolling-save-every 50 --save-every 500"
                    if n == 1000
                    else "--rolling-save-every 0 --save-every 50",
                    result,
                )
                self.assertIn(f"step_{n:05d}", result)
