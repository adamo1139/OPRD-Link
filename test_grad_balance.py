import unittest
import torch
import torch.distributed as dist
import torch.nn.functional as F

import pipeline
from grad_balance import BlockBalance, group_name
from link_v4 import geometry
from opd_loss import surrogate, response_inputs


def compare_balanced(stage, pairs, ref, args, seqs, rows, link, full):
    for _, m in pairs:
        m.grad = None
    args.current_step = 1
    args.equal_geometry = True
    balance = BlockBalance(stage, pairs)
    stats = balance.train(
        stage, seqs, link, args, "cpu", lambda *_: None, rows, dist.group.WORLD
    )
    assert abs(stats["grad_share_link"] - 0.85) < 1e-5
    assert abs(stats["balance/block16/link_share"] - 0.85) < 1e-5
    assert abs(stats["balance/norm/power_share"] - 2 / 3) < 1e-5
    assert "balance/head/link_norm" not in stats

    assert abs(stats["link_loss"] - 3 * stats["geo_corr"]) < 1e-5
    raw = []
    for term in ("power", "link", "sft"):
        ref.zero_grad(set_to_none=True)
        if term == "sft":
            for row in rows:
                ids = torch.tensor(row["ids"])
                logits = ref(ids[None], use_cache=False).logits[0, 1:3]
                (F.cross_entropy(logits, ids[2:4]) / len(rows)).backward()
        else:
            for mb in pipeline.microbatches(
                seqs, args.micro_tokens, args.micro_sequences
            ):
                states, _, last, _ = pipeline.capture(ref, mb, "cpu")
                if term == "link":
                    _, terms = geometry(states, mb, full, 0, 1.0)
                    loss = sum(
                        terms[k] * (stats["geo_corr"] / stats[k])
                        for k in ("geo_corr", "geo_var", "geo_cov")
                    )
                else:
                    h, y, old, teacher = response_inputs(last, mb)
                    lp = (
                        ref.lm_head(h)
                        .float()
                        .log_softmax(-1)
                        .gather(1, y[:, None])
                        .flatten()
                    )
                    loss = surrogate(lp, old, teacher, "power", args.power_alpha)
                (loss / (len(seqs) * 2)).backward()
        raw.append({k: p.grad for k, p in ref.named_parameters() if p.grad is not None})
    by_id = {id(p): m for p, m in pairs}
    for name, p in stage.named_parameters():
        group = group_name(name, stage.offset)
        if name.startswith("model.layers."):
            bits = name.split(".")
            bits[2] = str(int(bits[2]) + stage.offset)
            name = ".".join(bits)
        norms = [
            sum(g.square().sum() for k, g in grads.items() if group_name(k, 0) == group)
            ** 0.5
            for grads in raw
        ]
        shares = (2 / 3, 0.0, 1 / 3) if group in ("head", "norm") else (0.1, 0.85, 0.05)
        expected = sum(
            frac * norms[0] * grad[name] / n
            for grad, n, frac in zip(raw, norms, shares)
            if frac and name in grad and n > 0
        )
        if isinstance(expected, torch.Tensor):
            torch.testing.assert_close(
                by_id[id(p)].grad, expected, rtol=3e-4, atol=2e-6, msg=name
            )

    args.equal_geometry = False
    from unittest.mock import patch

    for term in ("geo_corr", "geo_var", "geo_cov"):
        args.geometry_only = term
        for _, m in pairs:
            m.grad = None
        balance = BlockBalance(stage, pairs, shares=(0.5, 0.0, 0.5))
        with patch(
            "pipeline.response_inputs", side_effect=AssertionError("OPD called")
        ):
            stats = balance.train(
                stage, seqs, link, args, "cpu", lambda *_: None, rows, dist.group.WORLD
            )
        torch.testing.assert_close(
            stats["link_loss"], stats[term], rtol=1e-6, atol=1e-8
        )
        assert "opd_surrogate" not in stats and stats["grad_share_power"] == 0
        assert abs(stats["grad_share_link"] - 0.5) < 1e-5
        assert stats["balance/head/sft_share"] == 1
        assert all(torch.isfinite(m.grad).all() for _, m in pairs if m.grad is not None)

    args.geometry_only = None
    for mode in ("var", "corr", "cov", "spectrum", "bw"):
        args.var_curriculum = mode
        for _, m in pairs:
            m.grad = None
        balance = BlockBalance(stage, pairs, interval=1, shares=(0.5, 0.0, 0.5))
        balance.history.extend([0.015] * 50)
        stats = balance.train(
            stage, seqs, link, args, "cpu", lambda *_: None, rows, dist.group.WORLD
        )
        expected = 0 if mode == "var" else 0.375
        assert abs(stats["grad_share_aux"] - expected) < 1e-5, stats["grad_share_aux"]
        assert abs(stats["grad_share_var"] - (0.5 - expected)) < 1e-5
        assert abs(stats["grad_share_sft"] - 0.5) < 1e-5
        assert all(torch.isfinite(m.grad).all() for _, m in pairs if m.grad is not None)


class BalanceTest(unittest.TestCase):
    def test_schedule(self):
        model = torch.nn.Module()
        model.offset = 0
        model.model = torch.nn.Module()
        model.model.layers = torch.nn.ModuleList([torch.nn.Linear(2, 1, bias=False)])
        p = next(model.parameters())
        balance = BlockBalance(model, [(p, p)])

        def run(step, n):
            p.grad = None

            def inject(x):
                p.grad = torch.tensor([x], dtype=torch.float32)

            return balance.combine(
                step,
                dict(
                    power=lambda: inject([1, 0]),
                    link=lambda: inject([0, n]),
                    sft=lambda: inject([-1, 0]),
                ),
            )[1]

        run(1, 2)
        torch.testing.assert_close(p.grad, torch.tensor([[0.05, 0.85]]))
        self.assertEqual(run(10, 4), {})
        torch.testing.assert_close(p.grad, torch.tensor([[0.05, 1.7]]))
        m = run(11, 4)
        self.assertAlmostEqual(m["balance/block01/link_weight"], 0.85 / 2.1)
        m = run(21, 10000)
        self.assertAlmostEqual(m["balance/block01/link_weight"], 0.85 / 4.2)
        self.assertTrue(torch.isfinite(p.grad).all())
        run(31, 0)
        self.assertTrue(torch.isfinite(p.grad).all())

        balance = BlockBalance(
            model,
            [(p, p)],
            interval=1,
            beta=0.8,
            shares=(0.70, 0.10, 0.20),
            start_step=125,
        )
        m = run(126, 2)
        for t, share in zip(("link", "power", "sft"), (0.7, 0.1, 0.2)):
            self.assertAlmostEqual(m[f"balance/block01/{t}_share"], share)
        self.assertAlmostEqual(balance.fraction("norm", "sft"), 2 / 3)
        self.assertAlmostEqual(balance.fraction("head", "power"), 1 / 3)
        self.assertAlmostEqual(run(127, 4)["balance/block01/link_weight"], 0.7 / 2.4)
        balance = BlockBalance(model, [(p, p)], interval=10, start_step=125)
        self.assertTrue(run(126, 2))
        self.assertFalse(run(131, 2))
        self.assertTrue(run(136, 2))
