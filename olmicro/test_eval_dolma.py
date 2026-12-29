import math
import unittest
from types import SimpleNamespace
import torch
from torch import nn
from eval_dolma import gather_nll, dolma_metrics, heldout, score, report, NAMES


class EvalTest(unittest.TestCase):
    def test_exclusion(self):
        configs = [
            dict(seed=42, sequences=10, calibration=5),
            dict(seed=8, sequences=4, calibration=12),
        ]
        ids, n = heldout(64, configs, 32, 1)
        used = set()
        for seed, count in [(42, 10), (8, 12)]:
            used.update(
                torch.randperm(64, generator=torch.Generator().manual_seed(seed))[
                    :count
                ].tolist()
            )
        self.assertEqual(len(used), n)
        self.assertEqual(len(set(ids.tolist()) - used), 32)
        self.assertEqual(ids.tolist(), heldout(64, configs, 32, 1)[0].tolist())
        with self.assertRaises(ValueError):
            heldout(64, configs, 64, 1)

    def test_periodic(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(11, 5)
                self.lm_head = nn.Linear(5, 11)

            def model(self, x, use_cache):
                return SimpleNamespace(last_hidden_state=self.emb(x))

        teacher, student = Model().eval(), Model()
        x = torch.randint(11, (3, 260))
        models = dict(teacher=teacher, student=student, candidate=teacher)
        rows = torch.stack([score(models, w) for w in x])
        ref = gather_nll(student, x, len(x), 0, 1)
        test = gather_nll(teacher, x, len(x), 0, 1)
        torch.testing.assert_close(ref, rows[:, 1, 0])
        torch.testing.assert_close(test, rows[:, 0, 0])
        self.assertTrue(student.training)
        self.assertFalse(teacher.training)
        self.assertFalse(ref.requires_grad)
        r = dolma_metrics(test, ref, test.mean().item())
        expected = report(rows, tuple(models))["candidate"]
        for key in ("nll", "ppl", "paired_se", "delta_vs_student"):
            self.assertAlmostEqual(r["dolma_" + key], expected[key])
        self.assertEqual(dolma_metrics(ref, ref, 1)["dolma_gap_closed_pct"], 0)

    def test_scoring(self):
        torch.manual_seed(7)
        emb = nn.Embedding(11, 5)

        def model(x, use_cache):
            return SimpleNamespace(last_hidden_state=emb(x))

        models = {
            k: SimpleNamespace(model=model, lm_head=nn.Linear(5, 11)) for k in NAMES
        }
        x = torch.randint(11, (2, 260))
        result = report(torch.stack([score(models, w) for w in x]))
        logits = {k: m.lm_head(emb(x[:, :-1])).flatten(0, 1) for k, m in models.items()}
        teacher = torch.distributions.Categorical(logits=logits["teacher"])
        for k, z in logits.items():
            nll = nn.functional.cross_entropy(z, x[:, 1:].flatten()).item()
            self.assertAlmostEqual(result[k]["nll"], nll, places=5)
            self.assertAlmostEqual(result[k]["ppl"], math.exp(result[k]["nll"]))
            cat = torch.distributions.Categorical(logits=z)
            for a, b, key in [
                (teacher, cat, "forward_kl"),
                (cat, teacher, "reverse_kl"),
            ]:
                self.assertAlmostEqual(
                    result[k][key],
                    torch.distributions.kl_divergence(a, b).mean().item(),
                    places=5,
                )
        self.assertEqual(result["teacher"]["top1"], 1)
        self.assertEqual(result["student"]["delta_vs_student"], 0)
