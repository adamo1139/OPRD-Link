"""Small CPU-only histories for shared-axis W&B comparison charts."""

from collections import defaultdict


class TrainingCharts:
    def __init__(self, layers):
        self.layers = layers
        self.history = defaultdict(list)

    def update(self, metrics):
        from training_utils import wandb_metrics

        values = wandb_metrics(metrics, self.layers)
        for key, value in values.items():
            if key != "optimizer_step" and isinstance(value, (int, float)):
                self.history[key].append((metrics["step"], value))
        return values

    def plots(self, plot):
        groups = {
            "link_loss": ("Training objective", ["train/loss", "train/link_loss"]),
            "top16": ("Link and reverse KL", ["train/link_loss", "train/top16_kl"]),
            "poweropd": ("PowerOPD surrogate", ["train/opd_surrogate"]),
            "logp_gap": ("Train vs rollout log probability", ["train/train_rollout_logp_abs_diff"]),
            "geometry": (
                "Angular distance",
                [f"train/{q}_{k}_distance" for q in ("hidden", "delta", "attention", "ffn") for k in ("global", "channel")],
            ),
            "norm": ("Squared log norm ratio", ["train/hidden_norm_error", "train/delta_norm_error"]),
            "v2_terms": ("Weighted component losses", [f"train/{q}_weighted" for q in
                ("hidden", "attention", "ffn", "embedding", "head")] + ["train/top16_kl"]),
            "token_relations": ("Token relation MSE", ["train/embedding_mse", "train/head_mse"]),
            "grad_norm": ("Gradient norm", ["train/grad_norm"]),
            "allocation_retries": (
                "Allocation retries per step (max across ranks)",
                ["train/alloc_retries_max"],
            ),
            "learning_rate": ("Learning rate", ["train/lr"]),
            "kl": (
                "Sampled-token KL: train / eval",
                [f"{p}/{k}" for p in ("train", "eval") for k in ("kl_k1", "kl_k3")],
            ),
            "step_time": (
                "Step stages (seconds)",
                [f"train/{k}" for k in ("t_generate", "t_teacher", "t_train", "t_sync")],
            ),
            "weight_sync": (
                "Weight sync (seconds)",
                [f"train/{k}" for k in ("t_sync_gather", "t_sync_send")],
            ),
            "vram": (
                "Peak VRAM across training ranks (GiB)",
                [f"train/{k}" for k in ("peak_allocated_gib", "peak_reserved_gib")],
            ),
            "throughput": (
                "Response tokens per second",
                [f"train/{k}" for k in ("generated_tok_s", "rollout_tok_s")],
            ),
            "response_length": (
                "Mean response length: train / eval",
                [f"{p}/len" for p in ("train", "eval")],
            ),
            "truncated": (
                "Truncated response fraction: train / eval",
                [f"{p}/truncated" for p in ("train", "eval")],
            ),
        }
        out = {}
        for name, (title, keys) in groups.items():
            keys = [k for k in keys if self.history[k]]
            if keys:
                out[f"charts/{name}"] = plot.line_series(
                    xs=[[x for x, _ in self.history[k]] for k in keys],
                    ys=[[y for _, y in self.history[k]] for k in keys],
                    keys=keys,
                    title=title,
                    xname="optimizer_step",
                )
        return out
