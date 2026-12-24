"""Optional CPU test with the local Poziomka remote code and random small weights."""

import sys
import tempfile
from test_link import fixture, score, link_loss
from transformers import AutoModelForCausalLM, AutoConfig
from moe_fast import patch_model

root = sys.argv[1]


def moe():
    c = AutoConfig.from_pretrained(root, trust_remote_code=True)
    c.update(
        dict(
            hidden_size=32,
            intermediate_size=64,
            vocab_size=64,
            head_dim=16,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_hidden_layers=2,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=16,
            moe_shared_expert_intermediate_size=16,
            n_group=1,
            topk_group=1,
        )
    )
    m = AutoModelForCausalLM.from_config(c, trust_remote_code=True, attn_implementation="sdpa")
    patch_model(m, chunk_tokens=16)
    return m.eval()


for sm, tm in [(True, False), (False, True), (True, True)]:
    with tempfile.TemporaryDirectory() as tmp:
        s, t, sl, tl, rows, a, r = fixture(tmp, moe() if sm else None, moe() if tm else None)
        assert bool(r["student"]["route_mass"]) == sm
        assert bool(r["teacher"]["route_mass"]) == tm
        mb = rows[:3]
        score(t, tl, mb, "cpu", 32, True)
        s.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        s.train()
        loss, m = link_loss(s, mb, sl, "cpu", a)
        loss.backward()
        assert loss.isfinite() and (not sm or s.model.layers[1].mlp.fused_experts.down.grad.norm() > 0)
        print(
            sm, tm, float(loss.detach()), s.model.layers[1].mlp.fused_experts.down.grad.norm() if sm else "-"
        )
