"""Periodic Nesterov update of local AdamW replicas on a single host."""

import torch
import torch.distributed as dist


class DiLoCo:
    def __init__(self, masters, interval, lr=0.7, momentum=0.9):
        self.interval = interval
        self.lr = lr
        self.momentum = momentum
        self.world = dist.get_world_size()
        self.leader = dist.get_rank() == 0
        self.updates = 0
        # Views remain valid because AdamW updates FP32 masters in place.
        self.parts = [
            chunk for p in masters for chunk in p.detach().view(-1).split(16 * 1024**2)
        ]
        if self.leader:
            self.reference = [x.to("cpu", copy=True) for x in self.parts]
            self.velocity = [torch.zeros_like(x) for x in self.reference]

    def due(self, step, final):
        return step == final or step % self.interval == 0

    @torch.no_grad()
    def sync(self):
        # Mean(reference - local) = reference - mean(local).
        # Reuse master storage. Local Adam moments survive this update.
        for x in self.parts:
            dist.reduce(x, dst=0)
        for i, x in enumerate(self.parts):
            if self.leader:
                ref, v = self.reference[i], self.velocity[i]
                delta = x.to("cpu", copy=True).mul_(-1 / self.world).add_(ref)
                v.mul_(self.momentum).add_(delta)
                ref.add_(delta, alpha=-self.lr).add_(v, alpha=-self.lr * self.momentum)
                x.copy_(ref)
            dist.broadcast(x, src=0)
        self.updates += 1
