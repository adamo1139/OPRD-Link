import copy
import tempfile
import unittest
from datetime import timedelta
from types import SimpleNamespace
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
import pipeline
from test_link import tiny
from prepare_sft import eligible
from sft_pp8 import batch


def worker(rank, store):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method="file://" + store,
        rank=rank,
        world_size=8,
        timeout=timedelta(seconds=45),
    )
    try:
        torch.manual_seed(9)
        ref = tiny(16, 16).train()
        opt = SimpleNamespace(objective="sft", micro_tokens=16, micro_sequences=2)
        stage = pipeline.partition(copy.deepcopy(ref), rank, opt, pipeline.PP8_CUTS)
        stage.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        pairs = pipeline.masters(stage)
        for size in (19, 3):
            rows = [
                dict(
                    ids=[1, i + 2, 3, 4, 5, 6] + [7] * (i % 3),
                    targets=[2, 3, 5 + i % 3],
                )
                for i in range(size)
            ]
            losses = []
            for r in rows:
                ids = torch.tensor(r["ids"])
                pos = torch.tensor(r["targets"])
                logits = ref(ids[None], use_cache=False).logits[0]
                losses.append(F.cross_entropy(logits[pos - 1], ids[pos]))
            loss = torch.stack(losses).mean()
            loss.backward()
            for training in (False, True):
                stats = batch(stage, rows, "cpu", opt, training)
                torch.testing.assert_close(
                    torch.tensor(stats["loss"]), loss.detach(), atol=2e-6, rtol=1e-5
                )
            grads = {id(p): m.grad for p, m in pairs}
            for k, p in stage.named_parameters():
                if k.startswith("model.layers."):
                    parts = k.split(".")
                    parts[2] = str(int(parts[2]) + stage.offset)
                    k = ".".join(parts)
                torch.testing.assert_close(
                    grads[id(p)], ref.get_parameter(k).grad, atol=2e-6, rtol=1e-4
                )
            ref.zero_grad()
            for _, m in pairs:
                m.grad = None
    finally:
        dist.destroy_process_group()


class SFTTest(unittest.TestCase):
    def test_schedule(self):
        with tempfile.TemporaryDirectory() as d:
            mp.start_processes(
                worker, args=(d + "/store",), nprocs=8, start_method="spawn"
            )

    def test_filter(self):
        row = dict(
            meta=dict(thinking="off"),
            jakosc=dict(ocena=50),
            messages=[dict(role=r, content="x") for r in ("user", "assistant")],
        )
        self.assertTrue(eligible(row))
        self.assertFalse(eligible(dict(row, meta=dict(thinking="on"))))
        self.assertFalse(eligible(dict(row, jakosc=dict(ocena=49.99))))
        row["messages"][-1]["reasoning_content"] = "abc"
        self.assertFalse(eligible(row))
