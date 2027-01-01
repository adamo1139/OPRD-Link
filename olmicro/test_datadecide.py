import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch
from safetensors.torch import save_file
import datadecide as dd
import link45
import d47
import d48
import train


class TestDataDecide(unittest.TestCase):
    def test_cov_schedule(self):
        import white_dd
        from link_v4 import terms, next_share

        self.assertEqual(next_share([0.01] * 49), 0)
        self.assertAlmostEqual(next_share([0.025] * 50), 0.375)
        self.assertEqual(next_share([0.01] * 50), 0.75)
        self.assertEqual(next_share([0.04] * 50), 0)
        pred = torch.randn(3, 10, 5, requires_grad=True)
        stats = terms(pred, torch.randn_like(pred))
        var, cov = stats["geo_var"], stats["geo_cov"]
        self.assertIs(white_dd.curriculum(pred, stats, 0)[0], var)
        mixed, _ = white_dd.curriculum(pred, stats, 0.75)

        def grad(x):
            return torch.autograd.grad(x.sum(), pred, retain_graph=True)[0]

        gv, gc = grad(var), grad(cov)
        ratio = gv.norm(dim=(1, 2)) / gc.norm(dim=(1, 2))
        torch.testing.assert_close(
            grad(mixed), 0.25 * gv + 0.75 * ratio[:, None, None] * gc
        )
        zero = terms(pred, torch.zeros_like(pred))
        self.assertTrue(torch.isfinite(white_dd.curriculum(pred, zero, 0.75)[0]).all())

    def test_schedule(self):
        from cpt import scheduled_lr

        for step, expected in [(1, 1e-6), (10, 1e-5), (20, 2e-5), (1000, 2e-5)]:
            self.assertAlmostEqual(scheduled_lr(2e-5, step, 20), expected, places=14)
        self.assertAlmostEqual(scheduled_lr(5e-6, 1, 5), 1e-6)
        self.assertEqual(scheduled_lr(5e-6, 1, 0), 5e-6)

    def test_pair(self):
        self.assertEqual(
            dd.LATE_PAIR["student"]["tokens"], 27852800000 if dd.SMALL else 44728320000
        )
        self.assertEqual(
            dd.LATE_PAIR["teacher"]["tokens"], 30006968320 if dd.SMALL else 50462720000
        )
        for key in ("student", "teacher"):
            self.assertTrue(dd.LATE_PAIR[key]["branch"].endswith("-seed-default"))

    @unittest.skipUnless(os.environ.get("OL_TEST_MODELS"), "Need Transformers")
    def test_mha(self):
        c = dict(
            embedding_size=128,
            d_model=32,
            mlp_ratio=8,
            n_layers=2,
            n_heads=2,
            max_sequence_length=128,
            layer_norm_eps=1e-6,
            rope_theta=10000,
            pad_token_id=1,
            eos_token_id=127,
        )
        torch.manual_seed(49)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            factory = train.load_transformers()

            def model():
                shapes = {"wte": (128, 32), "ln_f": (32,), "ff_out": (128, 32)}
                for i in range(2):
                    for key, shape in dict(
                        att_proj=(96, 32),
                        attn_out=(32, 32),
                        attn_norm=(32,),
                        ff_norm=(32,),
                        ff_proj=(256, 32),
                        ff_out=(32, 128),
                    ).items():
                        shapes[f"blocks.{i}.{key}"] = shape
                state = {
                    "model.transformer." + k + ".weight": torch.randn(*v) * 0.1
                    if len(v) > 1
                    else torch.ones(v)
                    for k, v in shapes.items()
                }
                src = root / "original.pt"
                save_file(state, str(src))
                dd.convert(src, root, c)
                m = factory.from_pretrained(
                    root, dtype=torch.float32, attn_implementation="sdpa"
                ).eval()
                x = torch.randn(5, 32)
                u, g = (
                    x
                    @ state["model.transformer.blocks.0.ff_proj.weight"]
                    .bfloat16()
                    .float()
                    .T
                ).chunk(2, -1)
                torch.testing.assert_close(
                    m.model.layers[0].mlp(x),
                    torch.nn.functional.silu(g)
                    * u
                    @ state["model.transformer.blocks.0.ff_out.weight"]
                    .bfloat16()
                    .float()
                    .T,
                )
                return m

            s, t = model(), model().requires_grad_(False)
            ids, mask, top = link45.rollout(
                s, torch.randint(100, (4, 8)), 8, top16=True
            )
            rows = link45.records(ids, mask, True)
            opts = dict(
                link45.OPTIONS,
                dim=4,
                channel=2,
                relation_anchors=16,
                relation_active=16,
            )
            args = SimpleNamespace(
                **opts, work_device="cpu", student_device="cpu", teacher_device="cpu"
            )
            with torch.no_grad():
                data, _ = link45.calibrate(
                    s, t, rows[:3], rows[3:], {}, args, signals=link45.SIGNALS
                )
            path = root / "components.pt"
            torch.save(data, path)
            left, right = [
                link45.load_link(path, k, "cpu", components=True, include_delta=True)
                for k in ("student", "teacher")
            ]
            vocab = list(range(125))
            # The full Link loader selects hidden, attention and FFN only.
            full_left, full_right = [
                link45.load_link(path, k, "cpu", components=True)
                for k in ("student", "teacher")
            ]
            full = link45.Link(s, full_left, full_right, vocab, opts)
            loss, stats = full(t, ids, mask, top, 221)
            torch.testing.assert_close(
                loss.detach(),
                stats["top16_kl"]
                + sum(stats[k + "_weighted"] for k in ("hidden", "attention", "ffn"))
                + 50 * (stats["embedding_mse"] + stats["head_mse"]),
            )
            loss.backward()
            for name, p in s.named_parameters():
                self.assertTrue(
                    p.grad is not None
                    and torch.isfinite(p.grad).all()
                    and p.grad.abs().sum() > 0,
                    name,
                )
            self.assertTrue(all(p.grad is None for p in t.parameters()))
            s.zero_grad(set_to_none=True)
            full_left["attention"]["rotation"].neg_()
            _, rotated = full(t, ids, mask, top, 221)
            self.assertNotEqual(
                stats["attention_weighted"].item(), rotated["attention_weighted"].item()
            )
            audit = d47.probe(s, t, ids[0], left, right, vocab, opts, True)
            for mode in d48.MODES:
                if mode != "control":
                    self.assertEqual(audit["1"]["grad"][mode]["all"]["norm"], 0)
                s.zero_grad(set_to_none=True)
                loss, _ = link45.Link(s, left, right, vocab, opts, d48_mode=mode)(
                    t, ids, mask, top, 221
                )
                loss.backward()
                self.assertTrue(
                    all(
                        p.grad is not None and torch.isfinite(p.grad).all()
                        for p in s.parameters()
                    )
                )
            s.zero_grad(set_to_none=True)
            kd = link45.Link(
                s, left, right, vocab, opts, d48_mode="channels", d50_a=True
            )
            loss, stats = kd(t, ids, mask, top, 221)
            self.assertNotIn("embedding_mse", stats)
            self.assertNotIn("top16_kl", stats)
            torch.testing.assert_close(
                loss.detach(),
                stats["link_loss"]
                + stats["final_norm_distance"]
                + 50 * stats["head_mse"],
            )
            loss.backward()
            for name, p in s.named_parameters():
                self.assertTrue(
                    p.requires_grad
                    and p.grad is not None
                    and torch.isfinite(p.grad).all()
                    and p.grad.abs().sum() > 0,
                    name,
                )
            self.assertTrue(all(p.grad is None for p in t.parameters()))
            base = stats["link_loss"]
            original_perm = left["hidden"]["perm"].clone()
            distances = {}
            left["native_groups"] = d48.native_groups(
                s.config.hidden_size, len(s.model.layers), 221, "cpu"
            )
            for mode in d48.HIDDEN_ABLATIONS + d48.ABLATIONS:
                if mode == "pca-local":
                    left["hidden"]["perm"].copy_(original_perm)
                if mode in ("random", "pca-random"):
                    rng = torch.random.get_rng_state()
                    d48.random_groups(
                        left, 221, ("hidden",) if mode == "pca-random" else d48.SIGNALS
                    )
                    torch.testing.assert_close(rng, torch.random.get_rng_state())
                s.zero_grad(set_to_none=True)
                kd = link45.Link(
                    s,
                    left,
                    right,
                    vocab,
                    opts,
                    d48_mode="channels",
                    d50_a=True,
                    ablation=mode,
                )
                loss, stats = kd(t, ids, mask, top, 221)
                distances[mode] = stats["link_loss"]
                loss.backward()
                for name, p in s.named_parameters():
                    self.assertTrue(
                        p.grad is not None
                        and torch.isfinite(p.grad).all()
                        and p.grad.abs().sum() > 0,
                        (mode, name),
                    )
            torch.testing.assert_close(distances["global"] + distances["local"], base)
            torch.testing.assert_close(sum(distances[k] for k in d48.SIGNALS) / 3, base)
            self.assertNotEqual(distances["procrustes"].item(), base.item())
            self.assertNotEqual(distances["random"].item(), base.item())
            self.assertGreater(
                distances["native-random"], distances["native-random-local"]
            )
            self.assertGreater(distances["hidden"], distances["pca-local"])
            import link06
            from unittest.mock import patch

            config = SimpleNamespace(
                seed=221,
                prefix=8,
                response=16,
                link06="diagonal",
                out=root,
                anchor_source=None,
            )
            net = link45.Link(
                s, dict(left), dict(right), vocab, opts, d48_mode="channels", d50_a=True
            )
            import d56

            windows = torch.randint(100, (192, 8))
            with (
                patch.object(link06.dist, "barrier"),
                torch.random.fork_rng(devices=[]),
            ):
                torch.random.default_generator.manual_seed(config.seed + 6000)
                link06.prepare(net, t, windows, config, 0)
            rng = torch.random.get_rng_state()
            ctx = d56.init_refresh(net, t, windows, config, 0)
            torch.testing.assert_close(rng, torch.random.get_rng_state())
            with patch.object(d56.dist, "broadcast"):
                self.assertAlmostEqual(d56.refresh(net, ctx, 0), 1, places=5)
            direct_norm = stats["final_norm_distance"]
            import flex55

            full = torch.eye(32).repeat(2, 1, 1)
            scores = flex55.scores(t, ids, full, 8, 8)
            self.assertTrue((scores > 0).all())
            self.assertTrue(all(p.grad is None for p in t.parameters()))
            selected, indices = flex55.select(full, scores, 4)
            self.assertTrue(torch.equal(indices, scores.topk(4).indices.sort(1).values))
            for mode in (
                "diagonal",
                "b",
                "c",
                "d55-c",
                "d56-b",
                "d57-b",
                "d57-channels",
                "d56-c",
                "ucka",
                "d56-a",
            ):
                if mode == "d56-a":
                    net.right["hidden"] = dict(right["hidden"], basis=full)
                    net.left["pca_groups"] = d48.native_groups(32, 2, 221, "cpu")
                if mode in ("d57-channels", "d56-c"):
                    net.right["hidden"] = (
                        right["hidden"]
                        if mode == "d57-channels"
                        else dict(right["hidden"], basis=selected)
                    )
                if mode == "d55-c":
                    net.right["hidden"] = dict(right["hidden"], basis=selected)
                net.left["link06_mode"] = mode
                if mode == "ucka":
                    data = torch.load(root / "anchors.pt", weights_only=True)
                    net.left["edges"] = [
                        list(enumerate(row))
                        for row in link06.soft_map(data["cka"]).tolist()
                    ]
                s.zero_grad(set_to_none=True)
                loss, stats = net(t, ids, mask, top, 221)
                if mode == "diagonal":
                    pilot_stats = stats
                elif mode == "d55-c":
                    baseline = loss.detach()
                elif mode == "d56-b":
                    cross_ref = stats["cross_relative_mse"]
                    self.assertGreater(stats["cross_relative_mse"], 0)
                    torch.testing.assert_close(
                        loss, baseline + d56.CROSS_WEIGHT * stats["cross_relative_mse"]
                    )
                elif mode in ("d57-b", "d57-channels"):
                    torch.testing.assert_close(stats["cross_relative_mse"], cross_ref)
                    self.assertNotIn("head_mse", stats)
                    self.assertNotIn("final_norm_distance", stats)
                    expected = cross_ref * d56.CROSS_WEIGHT
                    if mode == "d57-channels":
                        expected = expected + distances["pca-random"]
                    torch.testing.assert_close(loss, expected)
                    if mode == "d57-b":
                        import d63

                        params = list(s.parameters())
                        masters = [
                            torch.nn.Parameter(p.detach().float().clone())
                            for p in params
                        ]
                        terms = net(t, ids, mask, top, 221, raw_terms=True)
                        pure, info = d63.balanced(terms, params, masters, mask, 1)
                        torch.testing.assert_close(pure, cross_ref)
                        self.assertEqual(info["grad_share_cross"].item(), 1)
                        self.assertTrue(all(m.grad is not None for m in masters))
                    if mode == "d57-channels":
                        import audit61

                        g, x = net(t, ids, mask, top, 221, audit_terms=True)
                        torch.testing.assert_close((g + x) / mask.sum(), loss)
                        probe = audit61.probe(net, t, ids, 8, 8, 221)
                        stats61 = audit61.summarize(probe["grad"]["blocks"])
                        self.assertGreater(stats61["channels_share"], 0)
                        self.assertLess(stats61["channels_share"], 1)
                        self.assertIsNotNone(stats61["total_ce"])
                        import d63

                        params = list(s.parameters())
                        masters = [
                            torch.nn.Parameter(p.detach().float().clone())
                            for p in params
                        ]
                        terms = net(t, ids, mask, top, 221, raw_terms=True)
                        torch.testing.assert_close(terms[0], g)
                        torch.testing.assert_close(terms[1] * 0.1, x)
                        _, balanced = d63.balanced(terms, params, masters, mask, 0.5)
                        self.assertAlmostEqual(balanced["grad_share_cross"].item(), 0.5)
                        self.assertTrue(all(m.grad is not None for m in masters))
                        self.assertTrue(
                            all(param.grad is None for param in s.parameters())
                        )
                elif mode == "d56-c":
                    torch.testing.assert_close(
                        stats["original_final_distance"], stats["final_norm_distance"]
                    )
                    torch.testing.assert_close(loss, baseline)
                elif mode == "d56-a":
                    torch.testing.assert_close(
                        stats["final_norm_distance"], pilot_stats["final_norm_distance"]
                    )
                elif mode == "b":
                    torch.testing.assert_close(
                        stats["link_loss"], pilot_stats["link_loss"]
                    )
                    torch.testing.assert_close(
                        stats["final_norm_distance"], direct_norm
                    )
                elif mode == "c":
                    torch.testing.assert_close(
                        stats["link_loss"], distances["pca-random"]
                    )
                    torch.testing.assert_close(
                        stats["final_norm_distance"], pilot_stats["final_norm_distance"]
                    )
                loss.backward()
                for name, p in s.named_parameters():
                    self.assertTrue(
                        p.grad is not None
                        and torch.isfinite(p.grad).all()
                        and p.grad.abs().sum() > 0,
                        (mode, name),
                    )
            import white_dd
            import link_v3

            mask[0, 3:] = False
            valid = white_dd.valid_rows(ids, mask)
            self.assertEqual(len(valid[0]["ids"]), 11)
            data = white_dd.fit(
                s,
                t,
                valid,
                221,
                dict(white_dd.OPTIONS, center=2, bank=2, anchors=4, keys=8),
            )
            path = root / "white.pt"
            torch.save(data, path)
            sides = [link_v3.load(path, k, "cpu") for k in ("student", "teacher")]
            for version in (
                "v03",
                "v04",
                "v04-var",
                "v04-cov",
                "output",
                "v05",
                "v05-balanced",
            ):
                s.zero_grad(set_to_none=True)
                net = white_dd.White(s, *sides, vocab, opts, version=version)
                loss, stats = net(t, ids, mask, top, 221)
                self.assertEqual(stats["response_tokens"].item(), mask.sum().item())
                if version in ("v05", "v05-balanced"):
                    self.assertEqual(stats["secondary_target"].item(), 0)
                    torch.testing.assert_close(
                        stats["link_loss"], stats["geo_var"] * stats["geometry_weight"]
                    )
                    for i in range(50):
                        net.record_var(
                            dict(geo_var=6e-5 if i < 20 else 4e-5, cov_weight=0.0),
                            i + 1,
                        )
                    loss, stats = net(t, ids, mask, top, 221)
                    self.assertAlmostEqual(stats["secondary_target"].item(), 0.375)
                    net.record_var({k: v.item() for k, v in stats.items()}, 51)
                    self.assertEqual((net.first_active, net.active_steps), (51, 1))
                    geo = stats["link_loss"]
                    if version == "v05-balanced":
                        self.assertAlmostEqual(
                            stats["grad_share_geometry"].item(), 0.5, places=5
                        )
                    else:
                        self.assertEqual(stats["geometry_weight"].item(), 1)
                else:
                    geo = {
                        "output": 0,
                        "v03": stats["white_conditional_mse"],
                        "v04": stats["geo_corr"]
                        + 0.1 * (stats["geo_var"] + stats["geo_cov"]),
                        "v04-var": stats["geo_var"],
                        "v04-cov": stats["geo_cov"],
                    }[version]
                torch.testing.assert_close(
                    loss.detach(),
                    geo + stats["final_norm_distance"] + 50 * stats["head_mse"],
                )
                loss.backward()
                for name, p in s.named_parameters():
                    self.assertTrue(
                        p.grad is not None
                        and torch.isfinite(p.grad).all()
                        and p.grad.abs().sum() > 0,
                        name,
                    )
                self.assertTrue(all(p.grad is None for p in t.parameters()))
            (root / "tokenizer.json").touch()
            train.export(s, root, root / "export")
            loaded = factory.from_pretrained(
                root / "export", dtype=torch.float32, attn_implementation="sdpa"
            )
            torch.testing.assert_close(s(ids).logits, loaded(ids).logits)
