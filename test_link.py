import os
import tempfile
import threading
import unittest
from types import SimpleNamespace
from pathlib import Path
import torch
from batch_runtime import link_loss
from calibration import calibrate
from geometry import load_link, layer_loss, edge_terms, procrustes, sinkhorn
from teacher_server import score, server, request
from features import capture

os.environ["USE_TF"] = "0"
from transformers import LlamaForCausalLM, LlamaConfig


def tiny(width, depth):
    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size=64,
            hidden_size=width,
            intermediate_size=48,
            num_hidden_layers=depth,
            num_attention_heads=2,
            num_key_value_heads=1,
        )
    ).eval()


def fixture(root, student=None, teacher=None):
    torch.manual_seed(9)
    s = student if student is not None else tiny(16, 2)
    t = teacher if teacher is not None else tiny(24, 3)
    args = SimpleNamespace(
        dim=8,
        channel=2,
        work_device="cpu",
        student_device="cpu",
        teacher_device="cpu",
        gap_weight=1.0,
        epsilon=0.05,
        batch_tokens=32,
        edge_chunk=2,
        delta_weight=0.5,
        norm_weight=0.1,
    )
    rows = [dict(ids=torch.randint(1, 63, (8 + i % 6,)).tolist(), start=2 + i % 3) for i in range(19)]
    fit = [dict(r, positions=[4, 6, 7]) for r in rows[:14]]
    a, report = calibrate(s, t, fit, rows[14:], {}, args)
    path = Path(root) / "link.pt"
    torch.save(a, path)
    return s, t, load_link(path, "student", "cpu"), load_link(path, "teacher", "cpu"), rows, args, report


class LinkTest(unittest.TestCase):
    def test_alignment(self):
        x = torch.randn(100, 8)
        r = torch.linalg.qr(torch.randn(8, 8)).Q
        y = x @ r.T * 3
        rot, scale = procrustes(y.T @ x, y.square().sum().view(1), x.square().sum().view(1))
        torch.testing.assert_close(x @ rot.T * scale, y)
        p = sinkhorn(torch.rand(16, 40), 0.05)
        torch.testing.assert_close(p.sum(0), torch.full((40,), 1 / 40))
        torch.testing.assert_close(p.sum(1), torch.full((16,), 1 / 16))

    def test_nearly_diagonal_transport(self):
        cost = 1 - torch.eye(15, dtype=torch.float64)
        cost[0, 1] = 0.4
        plan = sinkhorn(cost, 0.05)
        for axis in (0, 1):
            self.assertLess((plan.double().sum(axis) - 1 / 15).abs().max(), 1e-7)
        # Diagonal scaling preserves cross ratios of the original kernel.
        logp = plan.double().log()
        cross = logp[0, 0] + logp[1, 1] - logp[0, 1] - logp[1, 0]
        self.assertAlmostEqual(cross.item(), 1.4 / 0.05, places=5)

    def test_loss_and_vjp(self):
        z = torch.randn(5, 8, requires_grad=True)
        targets = torch.randn(3, 5, 8)
        e = dict(
            rotation=torch.linalg.qr(torch.randn(1, 3, 8, 8)).Q,
            scale=torch.rand(1, 3),
            perm=torch.rand(1, 3, 4, 8).argsort(-1),
            plan=torch.rand(1, 3),
        )
        y = (targets @ e["rotation"][0].mT) * e["scale"][0, :, None, None]
        ref = e["plan"][0] @ edge_terms(z.expand_as(y), y, e["perm"][0], 2) @ torch.tensor([1.0, 1.0, 0.1])
        grad = torch.autograd.grad(ref, z)[0]
        for chunk in [1, 2, 4]:
            val, _ = layer_loss(z, targets, e, 0, 2, chunk, 0.1)
            torch.testing.assert_close(ref, val)
            torch.testing.assert_close(grad, torch.autograd.grad(val, z)[0])

    def test_both_stages(self):
        with tempfile.TemporaryDirectory() as root:
            s, t, sl, tl, rows, a, report = fixture(root)
            self.assertTrue(report["student"]["sources"][0]["weights"])
            self.assertFalse(torch.equal(sl["hidden"]["plan"], sl["delta"]["plan"]))
            mb = rows[:3]
            score(t, tl, mb, "cpu", 32, True)
            for row in mb:
                ids = torch.tensor([row["ids"]])
                lp = t(ids).logits.log_softmax(-1)[0, :-1].gather(1, ids[0, 1:, None]).flatten()
                torch.testing.assert_close(torch.tensor(row["logp"]), lp[row["start"] - 1 :])
            s.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            s.train()
            opt = torch.optim.AdamW(s.parameters(), lr=1e-5)
            before = s.model.layers[-1].mlp.down_proj.weight.detach().clone()
            loss, stats = link_loss(s, mb, sl, "cpu", a)
            loss.backward()
            opt.step()
            self.assertTrue(loss.isfinite())
            self.assertEqual(len(stats), 6)
            self.assertFalse(torch.equal(before, s.model.layers[-1].mlp.down_proj.weight))
            self.assertIsNone(s.model.norm.weight.grad)
            self.assertTrue(all(p.grad is None for p in t.parameters()))
            self.assertFalse(sl["delta"]["rotation"].requires_grad)
            self.assertFalse(s.model.layers[0]._forward_hooks)

    def test_binary_wire(self):
        with tempfile.TemporaryDirectory() as root:
            s, t, sl, tl, rows, a, _ = fixture(root)
            with server(0, t, tl, "cpu", 32) as http:
                thread = threading.Thread(target=http.serve_forever)
                thread.start()
                try:
                    url = f"http://127.0.0.1:{http.server_port}"
                    got = request(url, [dict(r) for r in rows[:5]], sl["digest"])
                    score(t, tl, rows[:5], "cpu", 32, True)
                    for x, y in zip(got, rows):
                        torch.testing.assert_close(x["z"], y["z"])
                    samples = [dict(r, top16=[list(range(15,-1,-1))]*(len(r["ids"])-r["start"])) for r in rows[:5]]
                    request(url, samples, sl["digest"])
                    for sample in samples:
                        ids = torch.tensor([sample["ids"]])
                        logits = t(ids).logits[0, sample["start"]-1:-1]
                        expected = logits.gather(1, torch.tensor(sample["top16"]))
                        torch.testing.assert_close(torch.tensor(sample["t_top16"]), expected)
                    self.assertNotIn("z", request(url, rows[6:7], sl["digest"], False)[0])
                finally:
                    http.shutdown()
                    thread.join()

    def test_positions(self):
        model = tiny(16, 2)
        r = dict(ids=[1, 2, 3, 4, 5], start=2)
        full = capture(model, [r], "cpu")[0]
        part = capture(model, [dict(r, positions=[3, 4])], "cpu")[0]
        for i in [-1, 0, 1]:
            torch.testing.assert_close(full[i][1:], part[i])


def parallel_step(rank, root, url):
    import torch.distributed as dist
    from batch_runtime import run_batch
    from datetime import timedelta

    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root}/rendezvous",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    try:
        # 5 uneven responses, batch size 2. Rank 1 needs a zero-weight dummy pass.
        s = tiny(16, 2)
        data = torch.load(Path(root) / "ref.pt", weights_only=True)
        s.load_state_dict(data["state"])
        args = SimpleNamespace(
            teacher=url, micro_tokens=32, micro_sequences=2, edge_chunk=2, norm_weight=0.1, delta_weight=0.5
        )
        sl = load_link(Path(root) / "link.pt", "student", "cpu")
        stats = run_batch(s, data["rows"], sl, args, "cpu", lambda *_: None, dist.group.WORLD)
        grad = s.model.embed_tokens.weight.grad
        dist.all_reduce(grad)
        torch.testing.assert_close(grad / 2, data["grad"], atol=2e-5, rtol=1e-4)
        torch.testing.assert_close(torch.tensor(stats["loss"]), data["loss"])
        assert stats["microbatches_per_rank"] == 2
        for seq, lp in zip(data["rows"], data["lp"]):
            torch.testing.assert_close(torch.tensor(seq["t_logp"]), torch.tensor(lp))
            assert "z" not in seq
    finally:
        dist.destroy_process_group()


class DistributedLinkTest(unittest.TestCase):
    def test_uneven_batch(self):
        import torch.multiprocessing as mp

        with tempfile.TemporaryDirectory() as root:
            s, t, sl, tl, rows, args, _ = fixture(root)
            mb = [dict(r) for r in rows[:5]]
            score(t, tl, mb, "cpu", 32, True)
            loss = link_loss(s, mb, sl, "cpu", args)[0] / sum(len(r["ids"]) - r["start"] for r in mb)
            loss.backward()
            torch.save(
                dict(
                    state=s.state_dict(),
                    rows=rows[:5],
                    grad=s.model.embed_tokens.weight.grad,
                    loss=loss.detach(),
                    lp=[r["logp"] for r in mb],
                ),
                Path(root) / "ref.pt",
            )
            with server(0, t, tl, "cpu", 32) as http:
                thread = threading.Thread(target=http.serve_forever)
                thread.start()
                try:
                    mp.spawn(parallel_step, args=(root, f"http://127.0.0.1:{http.server_port}"), nprocs=2)
                finally:
                    http.shutdown()
                    thread.join()
