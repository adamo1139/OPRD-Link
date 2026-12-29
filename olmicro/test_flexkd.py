from types import SimpleNamespace
import tempfile
import unittest
import torch
from torch import nn, distributed as dist, multiprocessing as mp
from eval_dolma import gather_nll, window_nll
from flexkd import FlexKD, rank_features


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(13, 5)
        self.lm_head = nn.Linear(5, 13, bias=False)

    def model(self, x, use_cache=False):
        return SimpleNamespace(last_hidden_state=self.emb(x))


def worker(rank, path):
    dist.init_process_group(
        "gloo", init_method="file://" + path, rank=rank, world_size=2
    )
    try:
        torch.manual_seed(42)
        s = Tiny()
        t = Tiny().requires_grad_(False)
        ids = torch.randint(13, (2, 132))
        local = ids[rank::2]
        torch.testing.assert_close(
            gather_nll(s, local, len(ids), rank, 2), window_nll(s, ids)
        )
        order, scores = rank_features(t, local, 5)
        th = t.emb(ids[:, :-1]).reshape(-1, 5).requires_grad_()
        ce = nn.functional.cross_entropy(t.lm_head(th), ids[:, 1:].flatten())
        g = torch.autograd.grad(ce, th)[0].abs().sum(0)
        torch.testing.assert_close(scores, g)
        torch.testing.assert_close(order, g.argsort(descending=True))
        ddp = nn.parallel.DistributedDataParallel(FlexKD(s))
        f, k = ddp(local, t, order)
        (k + 0.05 * f).backward()
        grads = [p.grad.clone() for p in s.parameters()]
        s.zero_grad(set_to_none=True)
        sh = s.emb(ids[:, :-1]).reshape(-1, 5)
        th = th.detach()
        expected = (
            (1 - nn.functional.cosine_similarity(sh, th[:, order], dim=0))
            .square()
            .sum()
        )
        kl = nn.functional.kl_div(
            t.lm_head(th).log_softmax(-1),
            s.lm_head(sh).softmax(-1),
            reduction="batchmean",
        )
        torch.testing.assert_close(f, expected)
        avg = k.detach().clone()
        dist.all_reduce(avg)
        torch.testing.assert_close(avg / 2, kl)
        (kl + 0.05 * expected).backward()
        torch.testing.assert_close(grads, [p.grad for p in s.parameters()])
        assert all(p.grad is None for p in t.parameters())
    finally:
        dist.destroy_process_group()


class TestFlex(unittest.TestCase):
    def test_ddp(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(worker, args=(tmp + "/init",), nprocs=2)
