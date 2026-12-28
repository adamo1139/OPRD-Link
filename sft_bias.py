"""Loss-free balancing for PP8. Each layer has one owner and sees the whole batch."""

from contextlib import contextmanager

import torch
import torch.distributed as dist


class RouterBias:
    def __init__(self, gates, rate):
        self.gates = list(gates)
        self.rate = rate
        if not self.gates or any(
            g.weight.requires_grad
            or g.expert_bias.dtype != torch.float32
            or "expert_bias" not in g.state_dict()
            for g in self.gates
        ):
            raise ValueError("Expected frozen routers with persistent FP32 bias")
        self.counts = [
            torch.zeros_like(g.expert_bias, dtype=torch.long) for g in self.gates
        ]

    @contextmanager
    def capture(self, mask):
        # Hooks exist only during the original forward, never during recomputation.
        handles = []
        valid = mask.flatten()[:, None]
        try:
            for gate, counts in zip(self.gates, self.counts):

                @torch.no_grad()
                def collect(module, inputs, output, dest=counts):
                    idx = output[0].reshape(valid.shape[0], module.top_k).long()
                    dest.scatter_add_(
                        0, idx.flatten(), valid.long().expand_as(idx).flatten()
                    )

                handles.append(gate.register_forward_hook(collect))
            yield
        finally:
            for handle in handles:
                handle.remove()

    @torch.no_grad()
    def update(self, tokens):
        counts = torch.stack(self.counts)
        expected = counts.new_tensor([tokens * g.top_k for g in self.gates])
        if not torch.equal(counts.sum(1), expected):
            raise RuntimeError("Wrong number of non-padding router assignments")
        loads = counts.float()
        avg = loads.mean(1, keepdim=True)
        direction = (avg - loads).sign()
        delta = self.rate * (direction - direction.mean(1, keepdim=True))
        for gate, change, local in zip(self.gates, delta, self.counts):
            gate.expert_bias.add_(change)
            local.zero_()
        bias = torch.stack([g.expert_bias for g in self.gates])
        # Only summarize across stages. Counts and corrections stay layer-local.
        stats = torch.stack(
            [
                (loads / avg).amax(1).sum(),
                (counts == 0).sum().float(),
                bias.square().mean(1).sum(),
                loads.new_tensor(len(self.gates)),
            ]
        )
        if dist.is_initialized():
            dist.all_reduce(stats)
        peak, unused, square, layers = stats.tolist()
        return dict(
            router_peak_over_mean=peak / layers,
            router_unused_per_layer=unused / layers,
            router_bias_rms=(square / layers) ** 0.5,
        )
