import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch

from geometry import identity, file_hash
from grad_balance import BlockBalance
from link_v4 import warm_start, next_share


class ResumeTest(unittest.TestCase):
    def test_cov400(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "runs/link-v05-cov-200"
            student = root / "eval-v05/cov"
            base = root / "base"
            for p in (run, student, base, root / "adapter"):
                p.mkdir(parents=True)
            for p in (student, base):
                for name in ("config.json", "tokenizer.json", "model.safetensors"):
                    (p / name).write_bytes(b"test")
            (student / "model.safetensors").write_bytes(b"cov")
            for name in (
                "adapter/white-v03.pt",
                "val.jsonl",
                "train.jsonl",
                "manifest.json",
            ):
                (root / name).write_bytes(b"test")
            settings = dict(
                objective="link-v4",
                seed=0,
                global_batch_size=64,
                samples=1,
                replay_batch=8,
                replay_dir=tmp,
                prompts="train",
                eval_prompts="val",
                eval_n=64,
                max_seq_len=2048,
                max_new_tokens=256,
                balance_gradients=True,
                balance_interval=1,
                balance_shares=[0.5, 0, 0.5],
                balance_ema=0.8,
                var_curriculum="cov",
            )
            (run / "args.json").write_text(
                json.dumps(
                    dict(settings, steps=200, student=str(base), link_digest="abc")
                )
            )
            (run / "published.json").write_text(
                json.dumps(
                    dict(
                        url="https://huggingface.co/RockTheBoat/poziomka-instruct-OPRD-Link-v05-cov-200/tree/"
                        + "a" * 40,
                        sha256=file_hash(student / "model.safetensors"),
                    )
                )
            )
            model = torch.nn.Module()
            model.offset = 0
            model.model = torch.nn.Module()
            model.model.layers = torch.nn.ModuleList(
                [torch.nn.Linear(2, 1, bias=False)]
            )
            p = next(model.parameters())

            def balance(start):
                return BlockBalance(
                    model,
                    [(p, p)],
                    interval=1,
                    beta=0.8,
                    shares=(0.5, 0, 0.5),
                    start_step=start,
                )

            old = balance(0)
            baseline = dict(step=0, eval=True, fixed_nll=0.67079, truncated=0.29)
            with (run / "metrics.jsonl").open("w") as stream:
                print(json.dumps(baseline), file=stream)
                for step in range(1, 201):
                    old.secondary = next_share(old.history)

                    def inject():
                        p.grad = torch.ones_like(p) * step

                    _, stats = old.combine(
                        step, dict(sft=inject, link=inject, aux=inject)
                    )
                    raw = 0.05 if step < 125 else 0.025
                    print(
                        json.dumps(
                            dict(
                                stats,
                                step=step,
                                secondary_target=old.secondary,
                                geo_var=raw,
                            )
                        ),
                        file=stream,
                    )
                    old.history.append(raw)
            new = balance(200)
            self.assertAlmostEqual(new.restore_history(run / "metrics.jsonl"), 0.375)
            for k in ("history", "scale", "weights", "ema"):
                self.assertEqual(getattr(old, k), getattr(new, k))
            opts = SimpleNamespace(
                **settings, student=str(student), steps=400, published_run=str(run)
            )
            self.assertEqual(warm_start(opts, identity(base), "abc"), (200, baseline))
            shutil.copy(Path(__file__).with_name("run_cov400.sh"), root)
            (root / "run_rig.sh").write_text("""echo "$LINK_STUDENT $@" > cmd
mkdir -p "$LINK_OUT/step_00400"
touch "$LINK_OUT/step_00400/checkpoint_complete"
echo ok > "$LINK_OUT/step_00400/model.safetensors"
""")
            subprocess.run(
                ["bash", str(root / "run_cov400.sh")],
                check=True,
                env=dict(
                    os.environ,
                    LINK_ROOT=tmp,
                    LINK_PY=sys.executable,
                    SFT_DATA=tmp,
                    PYTHONPATH=str(Path(__file__).resolve().parent),
                ),
            )
            cmd = (root / "cmd").read_text().split()
            self.assertEqual(cmd[0], str(student))
            self.assertIn("--warm-start", cmd)
            for key, val in [
                ("--steps", "400"),
                ("--save-every", "400"),
                ("--rolling-save-every", "0"),
                ("--published-run", str(run)),
            ]:
                self.assertEqual(cmd[cmd.index(key) + 1], val)
            (student / "model.safetensors").write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                warm_start(opts, identity(base), "abc")
