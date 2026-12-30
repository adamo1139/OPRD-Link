"""Matched response positions, before final norm. Shared across both stages."""

from contextlib import ExitStack
import torch
from geometry import SIGNALS, project


def blocks(model):
    return list(model.model.layers)[: model.config.num_hidden_layers]


def microbatches(seqs, max_tokens, max_sequences):
    out, cur = [], []
    for s in sorted(seqs, key=lambda s: len(s["ids"])):
        width = len(s["ids"])
        if width > max_tokens:
            raise ValueError("Sequence exceeds micro-token budget")
        if cur and (width * (len(cur) + 1) > max_tokens or len(cur) >= max_sequences):
            out.append(cur)
            cur = []
        cur.append(s)
    if cur:
        out.append(cur)
    return out


def capture(model, seqs, device, extras=False, *, inputs=None, retain_states=True, components=False, mid_residual=False):
    """Hooks only retain selected tokens. Delta is formed in FP32 before PCA."""
    width = max(len(s["ids"]) for s in seqs)
    ids = torch.zeros(len(seqs), width, dtype=torch.long)
    mask = torch.zeros_like(ids)
    pos = []
    for b, s in enumerate(seqs):
        end = len(s["ids"])
        if not 0 < s["start"] < end:
            raise ValueError("Empty prompt or response")
        ids[b, :end] = torch.tensor(s["ids"])
        mask[b, :end] = 1
        pos.extend(b * width + t for t in s.get("positions", range(s["start"], end)))
    index = torch.tensor(pos, device=device)

    def take(out):
        x = out[0] if isinstance(out, tuple) else out
        return x.reshape(-1, x.shape[-1]).index_select(0, index)

    states = {}
    aux = [{} for _ in blocks(model)]

    def first(_, args, kwargs):
        states[-1] = args[0] if args else kwargs["hidden_states"]

    def gate_hook(i):
        def hook(m, args, out):
            if isinstance(out, tuple) and len(out) == 3 and out[0].dtype == torch.long:
                ids, w = take(out[0]), take(out[1])
                aux[i]["routing"] = w.new_zeros(len(index), m.num_experts).scatter_(1, ids, w)

        return hook

    with ExitStack() as stack:

        def add(h):
            stack.callback(h.remove)

        layers = blocks(model) if retain_states else []
        if layers:
            add(layers[0].register_forward_pre_hook(first, with_kwargs=True))
        for i, layer in enumerate(layers):
            add(
                layer.register_forward_hook(
                    lambda m, a, o, i=i: states.__setitem__(i, o[0] if isinstance(o, tuple) else o)
                )
            )
            if mid_residual:
                norm = getattr(layer, "post_attention_layernorm", None)
                if norm is not None:
                    def record_mid(m, args, kwargs, i=i):
                        aux[i]["mid"] = take(args[0] if args else kwargs["hidden_states"])
                    add(norm.register_forward_pre_hook(record_mid, with_kwargs=True))
            if components:
                # Index outside checkpointed calls to avoid changing saved tensors.
                attn = getattr(layer, "attention", None)
                if attn is None:
                    attn = getattr(layer, "self_attn", None) or layer.linear_attn
                add(attn.register_forward_hook(
                    lambda m, a, o, i=i: aux[i].__setitem__("attention", o[0] if isinstance(o, tuple) else o)
                ))
                add(layer.mlp.register_forward_pre_hook(
                    lambda m, a, kw, i=i: aux[i].__setitem__("input", (a[0] if a else kw["hidden_states"]).detach()),
                    with_kwargs=True,
                ))
            if extras:
                for key in ("attention", "self_attn", "linear_attn", "mlp"):
                    if components and key != "mlp":
                        continue
                    module = getattr(layer, key, None)
                    if module is not None:
                        add(
                            module.register_forward_hook(
                                lambda m, a, o, i=i, k=key: aux[i].__setitem__(k, take(o))
                            )
                        )
                gate = getattr(getattr(layer, "mlp", None), "gate", None)
                if gate is not None:
                    add(gate.register_forward_hook(gate_hook(i)))
        ids = ids.to(device)
        kwargs = {"input_ids": ids} if inputs is None else {"inputs_embeds": inputs}
        last = model.model(**kwargs, attention_mask=mask.to(device), use_cache=False).last_hidden_state
    # Do differentiable indexing OUTSIDE checkpointed layer calls. Removed hooks
    # are not repeated on backward, so saving indices in them breaks recomputation.
    for i in states:
        states[i] = take(states[i])
    if components:
        for entry in aux:
            for k in ("input", "attention"):
                entry[k] = take(entry[k])
    return states, aux, last, ids


def feature(states, i, q, aux=None):
    if q in ("attention", "ffn"):
        layer = aux[i]
        key = "mlp" if q == "ffn" else next(k for k in ("attention", "self_attn", "linear_attn") if k in layer)
        return layer[key].float()
    if q not in SIGNALS:
        raise ValueError(f"Unknown signal {q}")
    h = states[i].float()
    return h if q == "hidden" else h - states[i - 1].float()


def targets_for(states, link, aux=None):
    return torch.stack(
        [
            torch.stack(
                [project(feature(states, i, q, aux), link[q], i).bfloat16() for i in range(len(states) - 1)]
            )
            for q in link.get("signals", SIGNALS)
        ]
    )
