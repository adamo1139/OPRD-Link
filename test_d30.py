import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import archive_d28 as d
from sft_roles import add_user_targets


class D30(unittest.TestCase):
    def test_mask(self):
        tok = Mock()
        tok.convert_tokens_to_ids.side_effect = {"<|im_start|>": 3, "<|im_end|>": 4}.get
        tok.encode.return_value = [3, 7]
        row = dict(
            id="a",
            ids=[3, 8, 2, 4, 3, 7, 9, 4, 3, 6, 1, 4, 3, 7, 5, 5, 4, 3, 6, 9, 4],
            targets=[10, 11, 19, 20],
        )
        self.assertEqual(add_user_targets([row], tok), 5)
        self.assertEqual(row["targets"], [6, 7, 10, 11, 14, 15, 16, 19, 20])
        with self.assertRaises(ValueError):
            add_user_targets([row], tok)

    def test_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            run = root / d.RUN
            final = run / "step_00313"
            rolling = run / "rolling/step_00300"
            for folder in (final, rolling):
                folder.mkdir(parents=True)
                (folder / d.WEIGHTS).write_bytes(b"weights")
                (folder / "checkpoint_complete").touch()
            a = dict(
                student="/models/poziomka_instruct_eksperyment_bieg15_5214.",
                objective="sft",
                parallel="pp8",
                smoke=False,
                global_batch_size=64,
                lr=1e-5,
                warmup_steps=5,
                dataset=dict(
                    limit=2048,
                    train=dict(sha256=d.DIGEST["train"]),
                    val=dict(sha256=d.DIGEST["val"]),
                ),
            )
            (run / "args.json").write_text(json.dumps(a))
            (run / "metrics.jsonl").write_text(
                json.dumps(dict(step=313, eval=True, loss=0.60848311))
            )
            with patch.object(d, "publish", side_effect=ValueError("verification")):
                with self.assertRaisesRegex(ValueError, "verification"):
                    d.archive(root, True)
            from geometry import file_hash

            with patch.object(d, "publish", return_value=file_hash(final / d.WEIGHTS)):
                d.archive(root, False)
                for folder in (final, rolling):
                    self.assertTrue((folder / d.WEIGHTS).exists())
                d.archive(root, True)
                for folder in (final, rolling):
                    self.assertFalse((folder / d.WEIGHTS).exists())

    def test_d30_retry_and_cleanup(self):
        import archive_d30 as q
        from geometry import file_hash

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            base = root / q.STUDENT
            for mode, (step, count, lr, roles) in q.RECIPES.items():
                run = root / f"run15-d30-{mode}-sft-pp8-train-test"
                folder = run / f"step_{step:05d}"
                folder.mkdir(parents=True)
                weights = folder / q.WEIGHTS
                if mode == "bias":
                    import torch
                    from safetensors.torch import save_file

                    save_file(
                        {
                            f"model.layers.{i}.mlp.gate.expert_bias": torch.ones(128)
                            for i in range(1, 16)
                        },
                        weights,
                    )
                else:
                    weights.write_bytes(b"test")
                digest = file_hash(weights)
                (folder / "checkpoint_complete").touch()
                a = dict(
                    student=str(base),
                    objective="sft",
                    parallel="pp8",
                    smoke=False,
                    global_batch_size=64,
                    warmup_steps=5,
                    lr=lr,
                    loss_roles=roles,
                    train_sequences=count,
                    train_routers=mode == "bias",
                    router_bias_update_rate=1e-3 if mode == "bias" else 0,
                    rolling_every=0,
                    dataset=dict(
                        limit=2048,
                        train=dict(sha256=q.DIGEST["train"]),
                        val=dict(sha256=q.DIGEST["val"]),
                    ),
                )
                (run / "args.json").write_text(json.dumps(a))
                (run / "metrics.jsonl").write_text(
                    json.dumps(dict(eval=True, step=step, targets=71368, loss=0.61))
                )
                with patch.object(q, "retry", side_effect=RuntimeError("HF failure")):
                    with self.assertRaises(RuntimeError):
                        q.archive(folder, mode, base)
                self.assertTrue(weights.exists())
                self.assertFalse((run / "published.json").exists())

                def verified(*args, receipt):
                    receipt.write_text(json.dumps(dict(sha256=digest)))
                    return digest

                with patch.object(q, "publish", side_effect=verified) as upload:
                    q.archive(folder, mode, base)
                    self.assertFalse(weights.exists())
                    self.assertTrue((run / "published.json").exists())
                    q.archive(folder, mode, base)
                    self.assertTrue(upload.call_args.args[2].endswith("-" + mode))
