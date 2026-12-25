"""Sampled-token OPD: frozen rollout reward times current log probability.

Minimize -sum(reward.detach() * log q_current).
Reward: log p_teacher - log q_rollout, or p_teacher**alpha - q_rollout**alpha.
Adapted from poziomka-destylacja/oprd_bridge. One update per fresh batch.
The scalar surrogate is not itself KL. KL is reported separately on rollouts.
"""

import math
import types

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def sampled_logp(logits, labels):
    return -F.cross_entropy(logits.float(), labels, reduction="none")


def validate_reward(mode, alpha):
    if mode not in ("log-ratio", "power"):
        raise ValueError("Unknown OPD reward mode")
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("power-alpha must be finite and positive")


def token_reward(rollout_logp, teacher_logp, mode="log-ratio", alpha=1.0):
    """Detached FP32 token reward; PowerOPD uses p_teacher**alpha - p_student**alpha.

    No division by alpha, clipping or batch normalization. Compute the difference
    with expm1 to preserve precision when teacher and student nearly agree.
    """
    validate_reward(mode, alpha)
    old, teacher = rollout_logp.detach().float(), teacher_logp.detach().float()
    if mode == "log-ratio":
        return teacher - old
    a, b = alpha * teacher, alpha * old
    # Both exponents are nonpositive log probabilities. The difference is bounded.
    magnitude = torch.exp(torch.maximum(a, b)) * (-torch.expm1(-torch.abs(a - b)))
    return torch.sign(a - b) * magnitude


def reward_stats(seqs, mode, alpha):
    old = torch.tensor([v for s in seqs for v in s["s_logp"]], dtype=torch.float32)
    teacher = torch.tensor([v for s in seqs for v in s["t_logp"]], dtype=torch.float32)
    reward = token_reward(old, teacher, mode, alpha)
    quantiles = torch.quantile(reward, torch.tensor([0.0, 0.05, 0.5, 0.95, 1.0]))
    result = dict(
        zip(("reward_min", "reward_p05", "reward_median", "reward_p95", "reward_max"), quantiles.tolist())
    )
    result.update(
        reward_mean=reward.mean().item(),
        reward_std=reward.std(unbiased=False).item(),
        reward_abs_mean=reward.abs().mean().item(),
    )
    return result


def surrogate(logp, rollout_logp, teacher_logp, mode="log-ratio", alpha=1.0):
    return -(logp * token_reward(rollout_logp, teacher_logp, mode, alpha)).sum()


def head_loss_forward(self, hidden, labels, rollout_logp, teacher_logp):
    # Chunk the output projection to bound peak logits memory.
    def chunk(h, target, old, teacher):
        logp = sampled_logp(F.linear(h, self.weight, self.bias), target)
        return surrogate(logp, old, teacher, self.opd_reward, self.power_alpha), logp.detach()

    losses, current = [], []
    for start in range(0, hidden.shape[0], self.opd_chunk_tokens):
        end = start + self.opd_chunk_tokens
        loss, logp = checkpoint(
            chunk,
            hidden[start:end],
            labels[start:end],
            rollout_logp[start:end],
            teacher_logp[start:end],
            use_reentrant=False,
            preserve_rng_state=False,
        )
        losses.append(loss)
        current.append(logp)
    return torch.stack(losses).sum(), torch.cat(current)


def patch_opd_head(head, chunk_tokens, reward="log-ratio", alpha=1.0):
    validate_reward(reward, alpha)
    if not isinstance(head, torch.nn.Linear):
        raise TypeError("Sampled OPD currently requires a linear LM head")
    if chunk_tokens < 1:
        raise ValueError("opd-logit-chunk must be positive")
    head.opd_chunk_tokens = chunk_tokens
    head.opd_reward = reward
    head.power_alpha = alpha
    head.forward = types.MethodType(head_loss_forward, head)


def response_inputs(last, seqs):
    """Hidden state at t-1 predicts response token at t; exclude prompt/padding."""
    hidden, labels, old, teacher = [], [], [], []
    for i, seq in enumerate(seqs):
        start, end = seq["start"], len(seq["ids"])
        if not 0 < start < end:
            raise ValueError("OPD requires a nonempty prompt and response")
        if len(seq["s_logp"]) != end - start or len(seq["t_logp"]) != end - start:
            raise ValueError("OPD log probabilities must match response tokens")
        hidden.append(last[i, start - 1 : end - 1])
        labels.extend(seq["ids"][start:end])
        old.extend(seq["s_logp"])
        teacher.extend(seq["t_logp"])
    return (
        torch.cat(hidden),
        torch.tensor(labels, device=last.device, dtype=torch.long),
        torch.tensor(old, device=last.device, dtype=torch.float32),
        torch.tensor(teacher, device=last.device, dtype=torch.float32),
    )


def rollout_top16(meta, count):
    rows = meta.get("output_top_logprobs")
    if not rows or len(rows) != count:
        raise ValueError("Missing or misaligned SGLang output_top_logprobs")
    ids = [[item[1] for item in row] for row in rows]
    if any(len(row) != 16 or len(set(row)) != 16 or min(row) < 0 for row in ids):
        raise ValueError("Expected 16 distinct student token IDs per response position")
    return ids


def top16_loss(head, hidden, labels, seqs):
    """Reverse KL on fixed rollout support, summed over response positions."""
    ids = torch.tensor([row for s in seqs for row in s["top16"]], device=hidden.device)
    teacher = torch.tensor([row for s in seqs for row in s["t_top16"]], device=hidden.device, dtype=torch.float32)
    if ids.shape != teacher.shape or ids.shape != (len(hidden), 16):
        raise ValueError("Misaligned top-16 targets")

    def chunk(h, target, candidates, scores):
        logits = head(h).float()
        logq = logits.gather(1, candidates).log_softmax(-1)
        logp = scores.detach().log_softmax(-1)
        kl = (logq.exp() * (logq - logp)).sum()
        with torch.no_grad():
            lp = sampled_logp(logits, target)
        return kl, lp

    parts = [checkpoint(chunk, *xs, use_reentrant=False, preserve_rng_state=False)
             for xs in zip(*(w.split(head.opd_chunk_tokens) for w in (hidden, labels, ids, teacher)))]
    return torch.stack([x[0] for x in parts]).sum(), torch.cat([x[1] for x in parts])
