import torch
from torch.nn import functional as F

# Backbone, final norm and output projection. D33 kept both readout modules frozen.
CASES = ("SSS", "STT", "DSS", "DTT", "DST", "DTS", "TTT")


@torch.no_grad()
def score(models, windows, cases=CASES):
    results = {key: [] for key in cases}
    for backbone, model in models.items():
        keys = [key for key in cases if key[0] == backbone]
        if not keys:
            continue
        for x in windows.split(4):
            residual = []
            # Reapply either norm to its input, never to an already normalized state.
            handle = model.model.norm.register_forward_pre_hook(
                lambda module, args: residual.append(args[0])
            )
            try:
                model.model(x, use_cache=False)
            finally:
                handle.remove()
            (raw,) = residual
            y = x[:, 1:].flatten()
            for key in keys:
                z = models[key[1]].model.norm(raw)[:, :-1].flatten(0, 1)
                head = models[key[2]].lm_head
                losses = torch.cat(
                    [
                        F.cross_entropy(head(h).float(), label, reduction="none")
                        for h, label in zip(z.split(256), y.split(256), strict=True)
                    ]
                )
                results[key].append(losses.view(len(x), -1).double().mean(1).cpu())
    values = {key: torch.cat(rows) for key, rows in results.items()}
    if not all(torch.isfinite(v).all() for v in values.values()):
        raise FloatingPointError("Nonfinite NLL")
    return values
