import os
import tempfile
import unittest
from datetime import timedelta
from types import SimpleNamespace
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import pipeline
from batch_runtime import link_loss
from test_link import tiny
from opd_loss import surrogate, response_inputs


def worker(rank, store, path):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank=rank, world_size=6, init_method="file://" + store, timeout=timedelta(seconds=45)
    )
    try:
        for mode in ("link-v4", "link-v3-poweropd", "link-v3", "link-v2", "link-top16", "link-poweropd", "link", "poweropd"):
            compare(rank, mode, path)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        dist.destroy_process_group()


def compare(rank, mode, path):
    from copy import deepcopy

    torch.manual_seed(13)
    if path:
        from transformers import AutoModelForCausalLM, AutoConfig
        from moe_fast import patch_model

        config = AutoConfig.from_pretrained(path, trust_remote_code=True)
        config.update(
            dict(
                hidden_size=16,
                intermediate_size=32,
                vocab_size=64,
                head_dim=8,
                num_attention_heads=2,
                num_key_value_heads=1,
                num_hidden_layers=16,
                num_experts=4,
                num_experts_per_tok=2,
                moe_intermediate_size=8,
                moe_shared_expert_intermediate_size=8,
                n_group=1,
                topk_group=1,
            )
        )
        ref = AutoModelForCausalLM.from_config(config, trust_remote_code=True, attn_implementation="sdpa")
        patch_model(ref, chunk_tokens=8)
    else:
        ref = tiny(16, 16)
    ref.float().train()
    args = SimpleNamespace(
        objective=mode,
        opd_logit_chunk=3,
        power_alpha=10.0,
        power_weight=0.7,
        geo_weight=0.02,
        top16_weight=0.4,
        micro_tokens=64,
        micro_sequences=2,
        delta_weight=0.5,
        norm_weight=0.1,
        edge_chunk=2,
    )
    stage = pipeline.partition(deepcopy(ref), rank, args)
    stage.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    edge = dict(
        mean=torch.zeros(16, 16),
        basis=torch.randn(16, 16, 4),
        plan=torch.ones(16, 2) / 32,
        rotation=torch.eye(4).expand(16, 2, 4, 4),
        scale=torch.ones(16, 2),
        perm=torch.arange(4).expand(16, 2, 4, 4),
    )
    link = dict(channel=2, hidden=edge, delta=edge)
    seqs = [
        dict(
            ids=torch.randint(1, 63, (4 + i % 6,)).tolist(),
            start=2 + i % 6,
            z=torch.randn(2, 2, 2, 4),
            s_logp=[-0.1, -0.4],
            t_logp=[-0.3, -0.03],
        )
        for i in range(15 if mode.startswith("link-") else 3)
    ]
    if mode in ("link-top16", "link-v2"):
        for seq in seqs:
            seq["top16"] = [torch.randperm(64)[:16].tolist() for _ in range(2)]
            seq["t_top16"] = torch.randn(2, 16).tolist()
    if mode == "link-v2":
        from link_v2 import components, endpoint
        from unittest.mock import patch
        args.seed = args.current_step = 1
        args.hidden_weight, args.attention_weight, args.ffn_weight = 8., 6., 25.
        args.embedding_weight = args.head_weight = 50.
        args.relation_active, args.relation_anchors = 8, 8
        args.teacher = "fixture"
        link.update(signals=("hidden", "attention", "ffn"), attention=edge, ffn=edge,
                    digest="test", vocab=list(range(64)))
        for seq in seqs:
            seq["z"] = torch.randn(3, 2, 2, 4)
        ref.offset = 0
    if mode in pipeline.WHITE:
        link = dict(mean=torch.randn(16, 1, 16), offset=torch.randn(16, 2, 16),
                    mu=torch.randn(16, 1, 16), white=torch.randn(16, 16, 16),
                    anchors=torch.randn(16, 16, 4), keys={3: 0}, depth=16, count=4, sites=list(range(16)))
        full = link.copy()
        for k in ("mean", "offset", "mu", "white", "anchors"):
            link[k] = full[k][stage.offset:pipeline.CUTS[rank+1]]
        link["sites"] = list(range(len(stage.model.layers)))
        for seq in seqs:
            seq["z"] = torch.randn(1, 16, 2, 4)
    pairs = pipeline.masters(stage)
    total = 0.0
    def run():
        return pipeline.train_pipeline(stage, seqs, link, args, "cpu", lambda *_: None)
    if mode == "link-v2":
        with patch("link_v2.fetch", side_effect=lambda url,digest,name,ids,n,device: torch.zeros(len(ids),n)):
            stats = run()
            for ref.offset, ref.is_last in [(0, False), (14, True)]:
                total += sum(float(v) for k,v in endpoint(ref, seqs, link, args, "cpu").items() if k.endswith("_weighted"))
            ref.offset = 0
    else:
        stats = run()
    for mb in pipeline.microbatches(seqs, args.micro_tokens, args.micro_sequences):
        loss = 0.0
        if mode == "link-v4":
            from link_v4 import geometry
            states, _, last, _ = pipeline.capture(ref, mb, "cpu")
            loss = geometry(states, mb, full, 0, args.geo_weight)[0]
            h, y, old, teacher = response_inputs(last, mb)
            lp = ref.lm_head(h).float().log_softmax(-1).gather(1, y[:, None]).flatten()
            loss += args.power_weight * surrogate(lp, old, teacher, "power", args.power_alpha)
        elif mode in pipeline.WHITE:
            import link_v3
            from probe_objectives import forward
            for r in mb:
                x, last = forward(ref, r, 1)
                loss += link_v3.local_loss(dict(enumerate(x[2::2])), [r], full, 0)
                if mode == "link-v3-poweropd":
                    h, y, old, teacher = response_inputs(last, [r])
                    lp = ref.lm_head(h).float().log_softmax(-1).gather(1, y[:, None]).flatten()
                    loss += args.power_weight * surrogate(lp, old, teacher, "power", args.power_alpha)
        elif mode == "link-v2":
            states, aux, _, _ = pipeline.capture(ref, mb, "cpu", components=True)
            loss = components(ref, states, aux, mb, link, args, "cpu")[0]
        elif mode != "poweropd":
            loss = link_loss(ref, mb, link, "cpu", args)[0]
        if mode in ("link-top16", "link-v2"):
            last = pipeline.capture(ref, mb, "cpu")[2]
            h = response_inputs(last, mb)[0]
            ids = torch.tensor([r for seq in mb for r in seq["top16"]])
            teacher = torch.tensor([r for seq in mb for r in seq["t_top16"]])
            q = torch.distributions.Categorical(logits=ref.lm_head(h).gather(1, ids))
            p = torch.distributions.Categorical(logits=teacher)
            loss += 0.4 * torch.distributions.kl_divergence(q,p).sum()
        elif mode not in ("link", *pipeline.WHITE):
            last = pipeline.capture(ref, mb, "cpu")[2]
            h, y, s, t = response_inputs(last, mb)
            lp = ref.lm_head(h).float().log_softmax(-1).gather(1, y[:, None]).squeeze(1)
            loss = loss + (0.7 if mode != "poweropd" else 1.0) * surrogate(lp, s, t, "power", 10.0)
        loss = loss / (len(seqs) * 2)
        loss.backward()
        total += loss.item()
    torch.testing.assert_close(stats["loss"], total, atol=2e-6, rtol=1e-5)
    if mode == "link-v3-poweropd":
        assert abs(stats["loss"] - stats["white_conditional_mse"] - stats["power_weighted"]) < 1e-5
        assert abs(stats["power_weighted"] - args.power_weight * stats["opd_surrogate"]) < 1e-5
    if mode == "link-v4":
        from sft_pp8 import batch
        rows = [dict(ids=r["ids"], targets=[2, 3]) for r in seqs[:3]]
        batch(stage, rows, "cpu", args, True, weight=0.2)
        for row in rows:
            ids = torch.tensor(row["ids"])
            logits = ref(ids[None], use_cache=False).logits[0, 1:3]
            (0.2 * torch.nn.functional.cross_entropy(logits, ids[2:4]) / len(rows)).backward()
    params = dict(ref.named_parameters())
    grads = {id(p): m.grad for p, m in pairs}
    for key, v in pipeline.local_state(stage).items():
        if key not in params:
            continue
        name = key
        if key.startswith("model.layers."):
            bits = key.split(".")
            bits[2] = str(int(bits[2]) - stage.offset)
            name = ".".join(bits)
        torch.testing.assert_close(
            grads[id(stage.get_parameter(name))], params[key].grad, atol=2e-5, rtol=2e-4, msg=key
        )
    if mode in ("link-top16", "link-v2", "link-v3-poweropd") and rank == 5:
        for param in (stage.lm_head.weight, stage.model.norm.weight):
            assert grads[id(param)].norm() > 0
    norm = pipeline.clip([m for _, m in pairs], 1.0)
    torch.testing.assert_close(
        norm, torch.nn.utils.clip_grad_norm_(ref.parameters(), 1.0), rtol=1e-4, atol=1e-5
    )
    if mode == "link-v4":
        from test_grad_balance import compare_balanced
        compare_balanced(stage, pairs, ref, args, seqs, rows, link, full)
    state = dict(pipeline.stream(stage, "cpu", dist.group.WORLD, export=True))
    if rank == 0:
        assert set(state) == set(ref.state_dict())
        for k, v in ref.state_dict().items():
            torch.testing.assert_close(state[k], pipeline.checkpoint_tensor(k, v))


class PPTest(unittest.TestCase):
    def test_six_stages(self):
        with tempfile.TemporaryDirectory() as td:
            mp.start_processes(
                worker, args=(td + "/store", os.getenv("TEST_BAILING")), nprocs=6, start_method="spawn"
            )
