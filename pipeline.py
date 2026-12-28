"""Non-interleaved 1F1B. One contiguous decoder stage per process, no data replicas."""

import time
from collections import deque
import torch
import torch.distributed as dist
from features import microbatches, capture
from batch_runtime import geometry_loss
from opd_loss import patch_opd_head, response_inputs, reward_stats, top16_loss
from teacher_server import request
from weight_sync import checkpoint_tensor, full_bf16

LOCAL_WHITE = ("link-v3", "link-v3-poweropd")
WHITE = (*LOCAL_WHITE, "link-v4")
PP8_CUTS = tuple(range(0, 17, 2))
CUTS = (0, 3, 6, 9, 12, 14, 16)


def partition(model, rank, args, cuts=CUTS):
    decoder = model.model
    if (
        len(decoder.layers) != cuts[-1]
        or model.config.tie_word_embeddings
        or getattr(decoder, "num_nextn_predict_layers", 0)
    ):
        raise ValueError("PP requires the expected decoder depth, untied embeddings and no MTP")
    model.offset = cuts[rank]
    model.is_last = rank == len(cuts) - 2
    decoder.layers = decoder.layers[model.offset : cuts[rank + 1]]
    if rank:
        model.set_input_embeddings(None)
    if not model.is_last:
        model.lm_head = None
        decoder.norm = torch.nn.Identity()
    elif args.objective in ("link-top16", "link-v2"):
        model.lm_head.opd_chunk_tokens = args.opd_logit_chunk
    elif args.objective == "link-v4":
        model.lm_head.opd_chunk_tokens = args.opd_logit_chunk
        model.lm_head.opd_reward = "power"
        model.lm_head.power_alpha = args.power_alpha
    elif args.objective not in ("link", "link-v3", "sft"):
        patch_opd_head(model.lm_head, args.opd_logit_chunk, "power", args.power_alpha)
    if args.objective in LOCAL_WHITE:
        # Keep hooks installed for non-reentrant checkpoint recomputation.
        for layer in decoder.layers[1:]:
            layer.register_forward_pre_hook(detach_block, with_kwargs=True)
    return model


def detach_block(module, args, kwargs):
    if args:
        return (args[0].detach(), *args[1:]), kwargs
    return args, dict(kwargs, hidden_states=kwargs["hidden_states"].detach())


def local_schedule(batches, forward, allocate, progress):
    """Only forward activations cross stage boundaries."""
    rank, world = dist.get_rank(), dist.get_world_size()
    for i, mb in enumerate(batches):
        x = exchange(rank - 1, incoming=allocate(mb)) if rank else None
        y, loss = forward(mb, x)
        if rank + 1 < world:
            exchange(rank + 1, outgoing=y)
        loss.backward()
        del y, loss, x
        progress(i + 1, len(batches))


def masters(model):
    """Accumulate BF16 microbatch gradients in FP32, keeping one optimizer copy."""
    pairs = []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        master = torch.nn.Parameter(p.detach().float().clone())

        def collect(param, target=master):
            if target.grad is None:
                target.grad = param.grad.float()
            else:
                target.grad.add_(param.grad)
            param.grad = None

        p.register_post_accumulate_grad_hook(collect)
        pairs.append((p, master))
    return pairs


@torch.no_grad()
def clip(params, limit):
    squares = torch.stack([p.grad.norm().square() for p in params if p.grad is not None]).sum()
    dist.all_reduce(squares)
    norm = squares.sqrt()
    if not torch.isfinite(norm):
        raise FloatingPointError("Nonfinite pipeline gradient")
    factor = (limit / (norm + 1e-6)).clamp(max=1)
    for p in params:
        if p.grad is not None:
            p.grad.mul_(factor)
    return norm


def exchange(peer, outgoing=None, incoming=None):
    """Pair opposing transfers in a single NCCL group to avoid send/send stalls."""
    ops = []
    if outgoing is not None:
        ops.append(dist.P2POp(dist.isend, outgoing.detach().contiguous(), peer))
    if incoming is not None:
        ops.append(dist.P2POp(dist.irecv, incoming, peer))
    for work in dist.batch_isend_irecv(ops):
        work.wait()
    return incoming


def schedule(batches, forward, allocate, progress):
    rank, world = dist.get_rank(), dist.get_world_size()
    count = len(batches)
    warm = min(world - rank - 1, count)
    queue = deque()
    done = 0

    def receive(i, grad=None):
        if rank:
            return exchange(rank - 1, grad, allocate(batches[i]) if i < count else None)

    def push(i, x):
        if x is not None:
            x.requires_grad_()
        y, loss = forward(batches[i], x)
        queue.append((x, y, loss))
        return y

    def backward(dy):
        nonlocal done
        x, y, loss = queue.popleft()
        roots, grads = [], []
        if dy is not None:
            roots.append(y)
            grads.append(dy)
        if loss is not None:
            roots.append(loss)
            grads.append(None)
        torch.autograd.backward(roots, grads)
        done += 1
        progress(done, count)
        return x.grad if rank else None

    for i in range(warm):
        exchange(rank + 1, push(i, receive(i)))
    if warm < count:
        x = receive(warm)
        for i in range(warm, count):
            y = push(i, x)
            dy = None
            if rank + 1 < world:
                dy = exchange(
                    rank + 1, y, torch.empty_like(queue[0][1], memory_format=torch.contiguous_format)
                )
            x = receive(i + 1, backward(dy))
    while queue:
        dy = exchange(
            rank + 1, incoming=torch.empty_like(queue[0][1], memory_format=torch.contiguous_format)
        )
        dx = backward(dy)
        if rank:
            exchange(rank - 1, dx)


def stage_loss(model, mb, x, link, args, device):
    premeasure = getattr(args, "measure_geo", False)
    use_link = args.objective != "poweropd" or premeasure
    v2 = args.objective == "link-v2"
    states, aux, last, _ = capture(model, mb, device, inputs=x, retain_states=use_link, components=v2)
    loss = None
    stats = {}
    if premeasure:
        from link_v4 import geometry, GEO_TERMS
        with torch.no_grad():
            _, raw = geometry(states, mb, link, model.offset, 1.)
            stats.update({k: raw[k] for k in GEO_TERMS})
    elif args.objective == "link-v4":
        from link_v4 import geometry
        loss, stats = geometry(states, mb, link, model.offset, args.geo_weight,
                               cov_weight=getattr(args, "geo_cov_weight", 0.1),
                               coefficients=getattr(args, "geo_coefficients", None),
                               extra=getattr(args, "spectral_term", None))
    elif args.objective in LOCAL_WHITE:
        from link_v3 import local_loss
        loss = local_loss(states, mb, link, model.offset)
        stats.update(link_loss=loss.detach(), white_conditional_mse=loss.detach())
    elif use_link:
        if v2:
            from link_v2 import components
            loss, stats = components(model, states, aux, mb, link, args, device)
        else:
            loss, stats = geometry_loss(states, mb, link, args, device, model.offset)
        stats["link_loss"] = loss.detach()
    if getattr(args, "balance_term", None) == "link":
        return last, loss, stats
    if model.is_last and args.objective not in ("link", "link-v3"):
        h, labels, old, teacher = response_inputs(last, mb)
        if args.objective in ("link-top16", "link-v2"):
            opd, logp = top16_loss(model.lm_head, h, labels, mb)
            stats["top16_kl"] = opd.detach()
            loss = loss + args.top16_weight * opd
        else:
            if args.objective == "link-v4" or getattr(args, "balance_term", None) == "power":
                from opd_loss import head_loss_forward
                opd, logp = head_loss_forward(model.lm_head, h, labels, old, teacher)
            else:
                opd, logp = model.lm_head(h, labels, old, teacher)
            stats["opd_surrogate"] = opd.detach()
            if args.objective in ("link-v3-poweropd", "link-v4"):
                stats["power_weighted"] = args.power_weight * opd.detach()
            loss = opd if loss is None else loss + args.power_weight * opd
        stats.update(
            student_nll=-logp.sum(),
            teacher_nll=-teacher.sum(),
            train_rollout_logp_abs_diff=(logp - old).abs().sum(),
        )
    return last, loss, stats


def train_pipeline(model, seqs, link, args, device, progress):
    model.train()
    batches = microbatches(seqs, args.micro_tokens, args.micro_sequences)
    tokens = sum(len(s["ids"]) - s["start"] for s in seqs)
    link_only = getattr(args, "balance_term", None) == "link"
    keys = ["loss"]
    if getattr(args, "measure_geo", False):
        from link_v4 import GEO_TERMS
        keys.extend(GEO_TERMS)
    if args.objective in WHITE:
        keys += ["link_loss", "white_conditional_mse"]
        if args.objective == "link-v4":
            keys += ["geo_corr", "geo_var", "geo_cov", "anchor_trace_ratio"]
            if getattr(args, "spectral_term", None):
                keys.append("geo_" + args.spectral_term)
        if not link_only and args.objective in ("link-v3-poweropd", "link-v4"):
            keys.append("power_weighted")
    elif args.objective != "poweropd":
        keys += ["link_loss"] + [
            q + "_" + k
            for q in link.get("signals", ("hidden", "delta"))
            for k in ("global_distance", "channel_distance", "norm_error")
        ]
    if not link_only and args.objective not in ("link", "link-v3"):
        keys.append("top16_kl" if args.objective in ("link-top16", "link-v2") else "opd_surrogate")
        keys += ["student_nll", "teacher_nll", "train_rollout_logp_abs_diff"]
    if args.objective == "link-v2":
        keys += ["hidden_weighted", "attention_weighted", "ffn_weighted",
                 "embedding_mse", "embedding_weighted", "head_mse", "head_weighted"]
    sums = torch.zeros(len(keys), device=device)
    if args.objective == "link-v2":
        from link_v2 import endpoint
        for k, v in endpoint(model, seqs, link, args, device).items():
            sums[keys.index(k)] += v * tokens
            if k.endswith("_weighted"):
                sums[0] += v * tokens

    def forward(mb, x):
        y, loss, stats = stage_loss(model, mb, x, link, args, device)
        if loss is not None:
            stats["loss"] = loss.detach()
        for k, v in stats.items():
            sums[keys.index(k)] += v.detach()
        return y, None if loss is None else loss / tokens

    def allocate(mb):
        return torch.empty(
            len(mb),
            max(len(s["ids"]) for s in mb),
            model.config.hidden_size,
            dtype=next(model.parameters()).dtype,
            device=device,
        )

    execute = local_schedule if args.objective in LOCAL_WHITE else schedule
    execute(batches, forward, allocate, progress)
    dist.all_reduce(sums)
    if not sums.isfinite().all():
        raise FloatingPointError("Nonfinite pipeline metrics")
    padded = sum(len(mb) * max(len(s["ids"]) for s in mb) for mb in batches)
    return dict(
        zip(keys, (sums / tokens).tolist()),
        microbatches_per_rank=len(batches),
        padding_ratio=1 - sum(len(s["ids"]) for s in seqs) / padded,
    )


def run_batch(model, seqs, link, args, device, progress, control, *, balance=None, rows=None):
    start = time.monotonic()
    use_link = args.objective != "poweropd"
    rank = dist.get_rank()
    logs = [None]
    if rank == 0:
        request(args.teacher, seqs, link["digest"], targets=use_link)
        logs[0] = [(s["t_logp"], s.get("t_top16")) for s in seqs]
    dist.broadcast_object_list(logs, src=0, group=control)
    for s, (lp, scores) in zip(seqs, logs[0]):
        if args.objective in ("link-top16", "link-v2"):
            s["t_top16"] = scores
        s["t_logp"] = lp
    if use_link:
        # Broadcast each target once. Keep the full batch in host memory only.
        if args.objective in WHITE:
            channels, layers, dim = 1, link["depth"], link["count"]
        else:
            channels = len(link.get("signals", ("hidden", "delta")))
            layers = link["hidden"]["plan"].size(1)
            dim = link["hidden"]["rotation"].size(-1)
        dtype = torch.float32 if args.objective in WHITE else torch.bfloat16
        for s in seqs:
            shape = (channels, layers, len(s["t_logp"]), dim)
            z = s["z"].to(device) if rank == 0 else torch.empty(shape, device=device, dtype=dtype)
            if z.shape != shape or z.dtype != dtype:
                raise ValueError("Wrong target shape")
            dist.broadcast(z, src=0)
            if rank:
                s["z"] = z.cpu()
    elapsed = time.monotonic() - start
    if balance is None:
        stats = train_pipeline(model, seqs, link, args, device, progress)
    else:
        stats = balance.train(model, seqs, link, args, device, progress, rows, control)
    for s in seqs:
        s.pop("z", None)
    if args.objective in ("poweropd", "link-poweropd", "link-v3-poweropd", "link-v4") and (balance is None or balance.targets["power"]):
        stats.update(reward_stats(seqs, "power", args.power_alpha))
    stats["teacher_seconds"] = elapsed
    return stats


def local_state(model):
    state = {}
    for name, value in model.state_dict().items():
        if name.startswith("model.layers."):
            parts = name.split(".")
            parts[2] = str(int(parts[2]) + model.offset)
            name = ".".join(parts)
        state[name] = value
    return state


@torch.no_grad()
def stream(model, device, control, names=None, export=False):
    """Route one tensor at a time to rank zero for HF export or serving."""
    state = local_state(model)
    rank = dist.get_rank()
    schemas = [None] * dist.get_world_size()
    dist.all_gather_object(schemas, {k: tuple(v.shape) for k, v in state.items()}, group=control)
    seen = set()
    for owner, schema in enumerate(schemas):
        for name, shape in schema.items():
            if name in seen:
                raise RuntimeError(f"Duplicate pipeline key {name}")
            seen.add(name)
            if names is not None and name not in names:
                continue
            value = None
            if rank == owner:
                value = checkpoint_tensor(name, state[name]) if export else full_bf16(state[name])
                if owner:
                    dist.send(value.contiguous(), dst=0)
            elif rank == 0:
                dtype = torch.float32 if export and ".mlp.gate." in name else torch.bfloat16
                value = torch.empty(shape, device=device, dtype=dtype)
                dist.recv(value, src=owner)
            yield name, value if rank == 0 else None
            del value
    if names and set(names) - seen:
        raise ValueError("Missing pipeline probe weight")


def sync(model, sender, rank0_call, device, control, names=None):
    start = time.monotonic()
    sent = 0
    size = 0
    # Workers wait for rank 0 to finish the complete update before generating.
    for name, value in stream(model, device, control, names):
        if value is not None:
            before = time.monotonic()
            sender.send(name, value)
            sent += time.monotonic() - before
            size += value.numel() * value.element_size()
    rank0_call(sender.finish if sender else lambda: None)
    return dict(t_sync_gather=time.monotonic() - start - sent, t_sync_send=sent, sync_gib=size / 1024**3)
