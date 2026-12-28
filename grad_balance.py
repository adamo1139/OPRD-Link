"""Blockwise norm balancing for sequential PP6 backward passes."""

import json
import math
from collections import defaultdict, deque
from types import SimpleNamespace

import torch
import torch.distributed as dist

import pipeline
from sft_pp8 import batch


def group_name(name, offset):
    if name.startswith("model.layers."):
        return f"block{int(name.split('.')[2]) + offset + 1:02d}"
    if name.startswith("lm_head."):
        return "head"
    if name.startswith("model.norm."):
        return "norm"
    if name.startswith(("model.word_embeddings.", "model.embed_tokens.")):
        return "embedding"
    raise ValueError(f"Unassigned parameter {name}")


class BlockBalance:
    """Each group lives on one PP rank. Keep a running sum and one raw gradient."""

    def __init__(
        self,
        model,
        pairs,
        interval=10,
        beta=0.95,
        shares=(0.85, 0.10, 0.05),
        start_step=0,
    ):
        if interval < 1 or not 0 <= beta < 1:
            raise ValueError("Invalid balance interval or EMA")
        if (
            len(shares) != 3
            or shares[0] <= 0
            or shares[1] < 0
            or shares[2] <= 0
            or not math.isclose(sum(shares), 1.0)
        ):
            raise ValueError(
                "Expected positive LINK/SFT and nonnegative PowerOPD shares summing to one"
            )
        self.start_step = start_step
        self.targets = dict(zip(("link", "power", "sft"), shares))
        self.output = dict(
            link=0.0, power=shares[1] / sum(shares[1:]), sft=shares[2] / sum(shares[1:])
        )
        self.history = deque(maxlen=50)
        self.secondary = 0.0
        self.interval, self.beta = interval, beta
        self.groups = defaultdict(list)
        names = {id(p): name for name, p in model.named_parameters()}
        for p, master in pairs:
            self.groups[group_name(names[id(p)], model.offset)].append(master)
        self.ema, self.weights, self.scale = {}, {}, {}

    def restore_history(self, path):
        """Replay the recorded per-block norm measurements without any model passes."""
        from link_v4 import next_share

        step = 0
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row.get("eval"):
                    continue
                step += 1
                if row["step"] != step:
                    raise ValueError("Non-contiguous balance history")
                self.secondary = row["secondary_target"]
                for group in self.groups:
                    for term in ("sft", "link", "aux"):
                        if self.fraction(group, term):
                            prefix = f"balance/{group}/{term}"
                            value = self.coefficient(group, term, row[prefix + "_norm"])
                            if not math.isclose(
                                value, row[prefix + "_weight"], rel_tol=1e-6
                            ):
                                raise ValueError(
                                    f"Balance mismatch at {step}: {prefix}"
                                )
                self.history.append(row["geo_var"])
        if step != self.start_step:
            raise ValueError("Incomplete balance history")
        return next_share(self.history)

    def fraction(self, group, term):
        if term == "aux":
            return (
                0.0
                if group in ("head", "norm")
                else self.targets["link"] * self.secondary
            )
        if term == "link" and group not in ("head", "norm"):
            return self.targets["link"] * (1 - self.secondary)
        return (self.output if group in ("head", "norm") else self.targets)[term]

    def coefficient(self, group, term, norm):
        key = group, term
        if not math.isfinite(norm):
            raise FloatingPointError(f"Invalid norm {key}")
        if norm <= 1e-12:
            return self.weights.get(key, 1.0)
        previous = self.ema.get(key, norm)
        self.ema[key] = self.beta * previous + (1 - self.beta) * norm
        # Preserve the initial per-group scale of the first active output objective before global clipping.
        scale = self.scale.setdefault(group, norm)
        value = self.fraction(group, term) * scale / self.ema[key]
        if key in self.weights:
            last = self.weights[key]
            value = max(last * 0.5, min(last * 2, value))
        self.weights[key] = value
        return value

    def combine(self, step, passes):
        measure = (step - self.start_step - 1) % self.interval == 0
        combined, metrics, results = {}, {}, {}
        order = ("power", "link", "sft") if self.targets["power"] else ("sft", "link")
        if self.secondary:
            order = (*order, "aux")
        for term in order:
            results[term] = passes[term]()
            for group, params in self.groups.items():
                if not self.fraction(group, term):
                    if any(p.grad is not None for p in params):
                        raise RuntimeError(f"Unexpected {term} gradient for {group}")
                    continue
                if measure:
                    norms = [p.grad.norm() for p in params if p.grad is not None]
                    norm = torch.stack(norms).norm().item() if norms else 0.0
                    weight = self.coefficient(group, term, norm)
                    metrics[f"balance/{group}/{term}_norm"] = norm
                    metrics[f"balance/{group}/{term}_weight"] = weight
                else:
                    weight = self.weights.get((group, term), 1.0)
                for p in params:
                    g, p.grad = p.grad, None
                    if g is None:
                        continue
                    if p in combined:
                        combined[p].add_(g, alpha=weight)
                    else:
                        combined[p] = g.mul_(weight)
                del g
        for p, g in combined.items():
            p.grad = g
        if measure:
            for group in self.groups:
                prefix = f"balance/{group}/"
                sizes = {
                    t: metrics[prefix + t + "_norm"] * metrics[prefix + t + "_weight"]
                    for t in passes
                    if self.fraction(group, t)
                }
                total = sum(sizes.values())
                for t, size in sizes.items():
                    metrics[prefix + t + "_share"] = size / total if total else 0.0
        return results, metrics

    def train(self, model, seqs, link, args, device, progress, rows, control):
        from link_v4 import next_share

        mode = getattr(args, "var_curriculum", None)
        self.secondary = next_share(self.history) if mode and mode != "var" else 0.0
        coefficients = None

        def rollout(term):
            nonlocal coefficients
            opt = SimpleNamespace(**vars(args))
            opt.balance_term = "link" if term == "aux" else term
            opt.power_weight = opt.geo_weight = 1.0
            if term == "power":
                opt.objective = "poweropd"
                opt.measure_geo = getattr(args, "equal_geometry", False)
            else:
                opt.geo_coefficients = coefficients
                if mode:
                    if term == "aux" and mode in ("bw", "spectrum"):
                        opt.spectral_term = mode
                    else:
                        opt.geometry_only = "geo_" + (mode if term == "aux" else "var")
                if getattr(opt, "geometry_only", None):
                    from link_v4 import GEO_TERMS

                    opt.geo_coefficients = tuple(
                        float(k == opt.geometry_only) for k in GEO_TERMS
                    )
            report = pipeline.train_pipeline(model, seqs, link, opt, device, progress)
            if term == "power" and getattr(args, "equal_geometry", False):
                from link_v4 import equal_weights

                coefficients = equal_weights(report)
            return report

        results, metrics = self.combine(
            args.current_step,
            dict(
                power=lambda: rollout("power"),
                link=lambda: rollout("link"),
                aux=lambda: rollout("aux"),
                sft=lambda: batch(model, rows, device, args, True),
            ),
        )
        geo = results["link"]
        stats = results.get("power", geo)
        for k in (
            "link_loss",
            "white_conditional_mse",
            "geo_corr",
            "geo_var",
            "geo_cov",
            "anchor_trace_ratio",
        ):
            stats[k] = geo[k]
        if mode:
            self.history.append(geo["geo_var"])
            stats.update(
                var_mean=sum(self.history) / len(self.history),
                secondary_target=self.secondary,
            )
            if self.secondary:
                stats["geo_" + mode] = results["aux"]["link_loss"]
                stats["link_loss"] += results["aux"]["link_loss"]
        ce = results["sft"]
        stats.update(replay_nll=ce["loss"], replay_targets=ce["targets"])
        # There is no single scalar loss for a block-dependent vector field.
        stats["loss"] = (
            stats.get("opd_surrogate", 0.0) + stats["link_loss"] + ce["loss"]
        )
        stats["unweighted_loss"] = stats["loss"]
        if metrics:
            reports = [None] * dist.get_world_size(control)
            dist.all_gather_object(reports, metrics, group=control)
            for report in reports:
                stats.update(report)
            for term in ("link", "power", "sft", "aux"):
                shares = [
                    v
                    for k, v in stats.items()
                    if k.startswith("balance/block") and k.endswith(f"/{term}_share")
                ]
                stats[f"grad_share_{term}"] = (
                    sum(shares) / len(shares) if shares else 0.0
                )
        if mode:
            stats["grad_share_var"] = stats["grad_share_link"]
            stats["grad_share_link"] += stats["grad_share_aux"]
        return stats
