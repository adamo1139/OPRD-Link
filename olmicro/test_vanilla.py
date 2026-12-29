import os
import unittest
import torch
from train import vanilla, response_mask, gap_closed, Objective, states, rollout


class Tests(unittest.TestCase):
    def test_loss(self):
        mask = response_mask(torch.tensor([[9, 9, 2], [3, 4, 9]]), 9)
        self.assertEqual(mask.tolist(), [[True, False, False], [True, True, True]])
        s = torch.tensor(
            [[[2.0], [10.0], [10.0]], [[1.0], [2.0], [3.0]]], requires_grad=True
        )
        t = torch.zeros_like(s, requires_grad=True)
        loss = vanilla([s, 2 * s], [t, t], mask)
        self.assertAlmostEqual(loss.item(), (4 + 14 / 3) / 2 * 2.5, places=5)
        loss.backward()
        self.assertIsNone(t.grad)
        self.assertEqual(s.grad[0, 1:].abs().sum(), 0)
        self.assertGreater(s.grad[1, 2], 0)

    def test_d35_offsets(self):
        from train import prompt_starts
        from types import SimpleNamespace

        a = SimpleNamespace(steps=102, batch=256, prefix=128, seed=221)
        original = torch.randint(
            9873, (108, 64), generator=torch.Generator().manual_seed(221)
        )
        torch.testing.assert_close(
            prompt_starts(a, 10000, 100, 6400), original[100:].reshape(2, 256)
        )

    def test_cpt_mix(self):
        import dolma
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import numpy as np

        self.assertEqual(sum(dolma.quotas().values()), 200000)
        self.assertEqual(set(dolma.SHARDS), set(dolma.quotas()))
        if not os.environ.get("OL_TEST_MODELS"):
            self.skipTest("Set OL_TEST_MODELS for tokenizer")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "student").symlink_to(
                Path(os.environ["OL_TEST_MODELS"]) / "student"
            )

            def fake(path, n, tok, eos):
                return np.full((n, dolma.LENGTH + 1), 1, dtype=np.int32)

            with (
                patch.object(dolma, "COUNT", 300),
                patch.object(dolma, "read_shard", side_effect=fake),
            ):
                dolma.prepare(root)
                data, _ = dolma.load(root)
            self.assertEqual(data.shape, (300, 2049))
            del data
            (root / f"{dolma.NAME}.npy").write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                dolma.load(root)

    def test_budget(self):
        from train import finish_due

        self.assertFalse(finish_due(1500, 2000, 110, 14))
        self.assertTrue(finish_due(1500, 2000, 100, 14))
        self.assertTrue(finish_due(2000, 2000, 3000, 14))

    def test_gap(self):
        self.assertEqual(gap_closed(4, 2, 3), 50)
        self.assertEqual(gap_closed(4, 2, 5), -50)

    def test_small_olmicro(self):
        from pathlib import Path

        if not os.environ.get("OL_TEST_MODELS"):
            self.skipTest("Set OL_TEST_MODELS to prepared asset root")
        from train import load_transformers

        AutoModelForCausalLM = load_transformers()
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(
            Path(os.environ["OL_TEST_MODELS"]) / "student", trust_remote_code=True
        )
        cfg.hidden_size = 32
        cfg.intermediate_size = 64
        cfg.num_hidden_layers = 2
        cfg.layer_types = ["linear_attention", "full_attention"]
        cfg.num_attention_heads = cfg.num_key_value_heads = 2
        cfg.linear_num_key_heads = cfg.linear_num_value_heads = 2
        cfg.head_dim = cfg.linear_key_head_dim = cfg.linear_value_head_dim = 16
        cfg.vocab_size = 128
        cfg.pad_token_id = 127
        cfg.eos_token_id = 126
        cfg.embed_scale = 1.0
        m = AutoModelForCausalLM.from_config(
            cfg, trust_remote_code=True, attn_implementation="sdpa"
        )
        x = torch.randint(100, (2, 8))
        ids, mask = rollout(m, x, 4)
        self.assertEqual(ids.shape, (2, 12))
        self.assertTrue(torch.equal(ids[:, :8], x))
        with torch.no_grad():
            pre = m.model(x, use_cache=True)
            nxt = m.model(
                ids[:, 8:9], past_key_values=pre.past_key_values, use_cache=True
            )
            full = m.model(ids[:, :9], use_cache=False)
            torch.testing.assert_close(
                nxt.last_hidden_state[:, -1],
                full.last_hidden_state[:, -1],
                atol=1e-4,
                rtol=1e-4,
            )
            target = states(m.model, ids, 8)
        from cpt import cpt_backward, NextTokenLoss
        from contextlib import nullcontext
        from copy import deepcopy

        cpt = deepcopy(m).requires_grad_(True)
        objective = NextTokenLoss(cpt)
        # Same direction, different scale: RMS/L2 normalization would give zero.
        with torch.no_grad():
            raw = states(cpt.model, ids[:, :-1].contiguous(), 0)
            expected_rd = torch.stack([h.float().square().mean() for h in raw]).mean()
            self.assertGreater(expected_rd.item(), 0)
            torch.testing.assert_close(
                objective(ids, [2 * h for h in raw]), expected_rd
            )
        objective.no_sync = nullcontext
        long_ids = torch.randint(100, (2, 2049))
        expected = cpt(long_ids, labels=long_ids, use_cache=False).loss
        expected.backward()
        grads = [v.grad.clone() for v in cpt.parameters()]
        actual = cpt_backward(objective, long_ids, 1)
        torch.testing.assert_close(actual, expected.detach())
        torch.testing.assert_close(
            [v.grad for v in cpt.parameters()], grads, rtol=1e-4, atol=1e-5
        )
        from cpt import snapshot_rd, mix_gradients
        import torch.distributed as dist
        import tempfile

        teacher = deepcopy(m).eval().requires_grad_(False)
        teacher.model.embed_tokens.weight.neg_()
        params = list(cpt.parameters())
        masters = [torch.nn.Parameter(x.detach().clone()) for x in params]
        with tempfile.TemporaryDirectory() as tmp:
            dist.init_process_group(
                "gloo", init_method=f"file://{tmp}/rd", rank=0, world_size=1
            )
            try:
                ddp = torch.nn.parallel.DistributedDataParallel(
                    objective, find_unused_parameters=True, gradient_as_bucket_view=True
                )
                for _ in range(2):
                    rd_loss = cpt_backward(ddp, ids, 1, teacher)
                    self.assertGreater(rd_loss.item(), 0)
                    self.assertIsNone(cpt.lm_head.weight.grad)
                    self.assertIsNone(cpt.model.norm.weight.grad)
                    rd = snapshot_rd(params)
                    cpt_backward(ddp, ids, 1)
                    metrics = mix_gradients(params, masters, rd, 0.1)
                    self.assertAlmostEqual(metrics["grad_share_cpt"], 0.1, places=5)
                    for x, master, g in zip(params, masters, rd, strict=True):
                        torch.testing.assert_close(
                            master.grad,
                            x.grad if g is None else x.grad + metrics["rd_scale"] * g,
                        )
                    self.assertTrue(all(x.grad is None for x in teacher.parameters()))
            finally:
                dist.destroy_process_group()
        from train import geometry

        stats = geometry(m, m, ids)
        self.assertAlmostEqual(stats["geometry/rms_ratio"], 1.0)
        self.assertAlmostEqual(stats["geometry/cosine"], 1.0, places=5)
        self.assertEqual(stats["geometry/raw_mse"], 0.0)
        from d34 import score, CASES, row_cosine, summarize
        from copy import deepcopy

        models = dict(S=m.eval(), D=deepcopy(m), T=deepcopy(m))
        with torch.no_grad():
            models["T"].model.norm.weight.mul_(2)
            models["T"].model.embed_tokens.weight.normal_()
            models["T"].lm_head.weight.neg_()
            models["D"].model.embed_tokens.weight.neg_()
            scores = score(models, ids)
            from d34 import embedding_swaps, swap_report

            originals = {k: v.model.embed_tokens for k, v in models.items()}
            swaps = embedding_swaps(models, ids)
            self.assertEqual(set(swaps), {"TSTT", "TDTT", "STTT", "TSSS", "TDSS"})
            self.assertTrue(
                all(models[k].model.embed_tokens is v for k, v in originals.items())
            )
            for emb, body, norm, head in swaps:
                hybrid = deepcopy(models[body])
                hybrid.model.embed_tokens = models[emb].model.embed_tokens
                hybrid.model.norm = models[norm].model.norm
                hybrid.lm_head = models[head].lm_head
                expected = torch.nn.functional.cross_entropy(
                    hybrid(ids, use_cache=False).logits[:, :-1].transpose(1, 2),
                    ids[:, 1:],
                    reduction="none",
                ).mean(1)
                torch.testing.assert_close(
                    swaps[emb + body + norm + head].float(), expected
                )
            self.assertAlmostEqual(
                swap_report(scores | swaps)["TDTT_minus_TSTT"]["delta_nll"],
                (swaps["TDTT"] - swaps["TSTT"]).mean().item(),
            )
            for key in CASES:
                hybrid = deepcopy(models[key[0]])
                hybrid.model.norm = models[key[1]].model.norm
                hybrid.lm_head = models[key[2]].lm_head
                logits = hybrid(ids, use_cache=False).logits[:, :-1]
                expected = torch.nn.functional.cross_entropy(
                    logits.transpose(1, 2), ids[:, 1:], reduction="none"
                ).mean(1)
                torch.testing.assert_close(scores[key].float(), expected)
            self.assertAlmostEqual(
                row_cosine(m.lm_head.weight, models["T"].lm_head.weight)["mean"],
                -1.0,
                places=5,
            )
            self.assertAlmostEqual(
                summarize(scores)["teacher_readout_delta"],
                (scores["DTT"] - scores["STT"]).mean().item(),
            )
        from train import transplant

        fresh = deepcopy(m)
        teacher = deepcopy(models["T"]).requires_grad_(False)
        teacher.model.embed_norm.weight.zero_()
        transplant(fresh, teacher)
        torch.testing.assert_close(
            score({"S": fresh}, ids, ("SSS",))["SSS"], swaps["TSTT"]
        )
        frozen = {"model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"}
        for k, param in fresh.named_parameters():
            self.assertEqual(param.requires_grad, k not in frozen, k)
            ref = dict((teacher if k in frozen else m).named_parameters())[k]
            torch.testing.assert_close(param, ref)
            self.assertNotEqual(param.data_ptr(), ref.data_ptr())
        from train import backward_batch, readout_nll
        from contextlib import nullcontext
        from unittest.mock import Mock

        d, t = models["D"], models["T"]
        for key, value in readout_nll(d, t, ids).items():
            self.assertAlmostEqual(value, scores[key].mean().item())
        obj = Objective(d.model, normalized=True)
        obj.no_sync = Mock(side_effect=nullcontext)

        def run(micro):
            result = backward_batch(obj, t, ids, mask, 8, micro)
            return result, [
                p.grad.clone() for p in obj.parameters() if p.grad is not None
            ]

        full = run(2)
        split = run(1)
        torch.testing.assert_close(full, split, atol=1e-5, rtol=1e-4)
        obj.no_sync.assert_called_once()
        loss = Objective(m.model)(ids, mask, [0.5 * t for t in target])
        loss.backward()
        for name, p in m.model.named_parameters():
            if name.startswith("norm."):
                self.assertIsNone(p.grad)
            else:
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(torch.isfinite(p.grad).all(), name)

    def test_rolling(self):
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from pathlib import Path
        from unittest.mock import patch
        from train import HASHES, save_due, save_step
        from safetensors.torch import load_file

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in HASHES:
                if name.startswith("student/") and not name.endswith(".safetensors"):
                    (root / name).parent.mkdir(exist_ok=True)
                    (root / name).touch()
            a = SimpleNamespace(
                root=root, out=root, steps=30, rolling_every=10, smoke=False
            )
            m = torch.nn.Linear(2, 2)
            self.assertEqual([i for i in range(1, 31) if save_due(a, i)], [10, 20, 30])
            save_step(m, a, 10)
            latest = root / "rolling/latest"
            with patch("safetensors.torch.save_file", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    save_step(m, a, 20)
            self.assertEqual(latest.resolve(strict=True).name, "step_00010")
            self.assertTrue((latest / "checkpoint_complete").exists())
            with torch.no_grad():
                m.weight.add_(1)
            save_step(m, a, 20)
            save_step(m, a, 30)
            self.assertFalse((root / "rolling/step_00010").exists())
            self.assertEqual(latest.resolve(strict=True).name, "step_00020")
            for folder in (latest, root / "step_00030"):
                torch.testing.assert_close(
                    load_file(folder / "model.safetensors")["weight"], m.weight
                )
            a.rolling_every = 0
            self.assertFalse(save_due(a, 10))
            self.assertTrue(save_due(a, 30))
            a.smoke = True
            self.assertFalse(save_due(a, 30))

    def test_normalized(self):
        from train import geometry_sums

        s = torch.tensor([[[3.0, 4.0], [1.0, 0.0], [8.0, 9.0]]], requires_grad=True)
        t = torch.tensor([[[6.0, 8.0], [0.0, 3.0], [4.0, 5.0]]], requires_grad=True)
        mask = torch.tensor([[True, True, False]])
        loss = vanilla([s], [t], mask, normalized=True)
        torch.testing.assert_close(loss, torch.tensor(1.0))
        torch.testing.assert_close(
            loss, vanilla([s * 0.01], [t * 5], mask, normalized=True)
        )
        loss.backward()
        self.assertIsNone(t.grad)
        self.assertEqual(s.grad[:, 2].abs().sum(), 0)
        torch.testing.assert_close((s * s.grad).sum(-1), torch.zeros(1, 3))
        a, b, cos, mse, radial, n = geometry_sums(s, 2 * s)
        torch.testing.assert_close(b, 4 * a)
        torch.testing.assert_close(cos, n)
        torch.testing.assert_close(mse, radial)
