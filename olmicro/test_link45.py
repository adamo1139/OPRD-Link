import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch
import link45 as link
from train import load_transformers


class TestLink45(unittest.TestCase):
    def test_positions(self):
        rows = link.records(
            torch.arange(12).reshape(2, 6),
            torch.tensor([[True, False, False], [True, True, False]]),
        )
        self.assertEqual([r["positions"] for r in rows], [[3], [3, 4]])
        self.assertEqual(
            link.training_ids(torch.arange(7), torch.tensor([2, 4]), 4).tolist(),
            [0, 1, 3, 5],
        )

    @unittest.skipUnless(os.environ.get("OL_TEST_MODELS"), "Need Olmicro code")
    def test_link(self):
        factory = load_transformers()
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
        torch.manual_seed(4)

        def model():
            return factory.from_config(
                cfg, trust_remote_code=True, attn_implementation="sdpa"
            ).eval()

        s, t = model(), model().requires_grad_(False)
        ids, mask, top = link.rollout(s, torch.randint(100, (4, 8)), 8, top16=True)
        rows = link.records(ids, mask, True)
        opts = dict(
            link.OPTIONS, dim=4, channel=2, relation_anchors=16, relation_active=16
        )
        opt = SimpleNamespace(
            **opts, work_device="cpu", student_device="cpu", teacher_device="cpu"
        )
        data, stats = link.calibrate(
            s, t, rows[:3], rows[3:], {}, opt, signals=link.SIGNALS
        )
        self.assertIn("linear_attn", stats["student"]["sources"][0]["activations"])
        self.assertIn("self_attn", stats["student"]["sources"][1]["activations"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "link.pt"
            torch.save(data, path)
            left, right = [
                link.load_link(path, k, "cpu", components=True)
                for k in ("student", "teacher")
            ]
        kd = link.Link(s, left, right, list(range(125)), opts)
        loss, stats = kd(t, ids, mask, top, 12)
        loss.backward()
        self.assertTrue(all(p.grad is None for p in t.parameters()))
        for name, p in s.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        self.assertAlmostEqual(stats["response_tokens"].item(), mask.sum().item())
        for k in [
            "ffn_weighted",
            "attention_weighted",
            "hidden_weighted",
            "embedding_mse",
            "head_mse",
            "top16_kl",
        ]:
            self.assertGreater(stats[k].item(), 0)
