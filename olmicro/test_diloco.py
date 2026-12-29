import tempfile
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from diloco import DiLoCo


def worker(rank, path):
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method="file://" + path
    )
    try:
        masters = [
            torch.nn.Parameter(torch.tensor([1.0, 2.0])),
            torch.nn.Parameter(torch.tensor(3.0)),
        ]
        refs = [torch.nn.Parameter(x.detach().clone()) for x in masters]
        sgd = torch.optim.SGD(refs, lr=0.7, momentum=0.9, nesterov=True)
        outer = DiLoCo(masters, 2)
        for step in (1, 2, 3):
            with torch.no_grad():
                for i, x in enumerate(masters):
                    x.sub_((rank + 1) * (i + 1) * step)
            if not outer.due(step, 3):
                assert step == 1
                continue
            for i, ref in enumerate(refs):
                # Each interval covers a sum of step indices of 3.
                ref.grad = torch.full_like(ref, 1.5 * (i + 1) * 3)
            sgd.step()
            outer.sync()
            for x, ref in zip(masters, refs, strict=True):
                torch.testing.assert_close(x, ref)
        assert outer.updates == 2
    finally:
        dist.destroy_process_group()


class TestDiLoCo(unittest.TestCase):
    def test_nesterov_and_partial_interval(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(worker, args=(tmp + "/init",), nprocs=2)
