#!/usr/bin/env python3
"""OPRD-Link training on fresh SGLang responses."""

import argparse
import pipeline
from opd_loss import rollout_top16
import json
import os
import random
import shutil
import time
import urllib.request
from datetime import timedelta
from pathlib import Path

import common  # noqa: F401  (USE_TF=0)
import numpy as np
import torch
import torch.distributed as dist

from common import read_jsonl, render_prompt_ids
from moe_fast import moe_blocks, patch_model
from teacher_server import request
from training_utils import prune_checkpoints, resolve_batch_size, lr_multiplier, publish_rolling_checkpoint
from weight_sync import ServingSync, sync_model, checkpoint_tensor, hf_views
from wandb_charts import TrainingCharts
from geometry import load_link, identity
from batch_runtime import run_batch


def post(url, payload, timeout=3600):
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def log0(*a):
    if dist.get_rank() == 0:
        print(*a, flush=True)


# ---------------------------------------------------------------- rollouty i nauczyciel (rank 0)


class Rollouts:
    def __init__(self, args, tok):
        self.args, self.tok = args, tok
        self.generate_seconds = self.teacher_seconds = 0.0
        self.im_end = tok.convert_tokens_to_ids("<|im_end|>")
        self.prompts = [r for r in read_jsonl(args.prompts) if r.get("split", "train") == "train"]
        self.eval_prompts = [
            r for r in read_jsonl(args.eval_prompts or args.prompts) if r.get("split") == "val"
        ]
        # Zachowujemy pelna historie; odrzucamy za dlugie prompty zamiast ucinać rozmowe.
        budget = args.max_seq_len - args.max_new_tokens
        for name in ("prompts", "eval_prompts"):
            rows = getattr(self, name)
            kept = [p for p in rows if len(render_prompt_ids(tok, p["messages"], False)) <= budget]
            print(
                f"{name}: {len(kept)}/{len(rows)} miesci sie w limicie {budget} tokenow promptu", flush=True
            )
            setattr(self, name, kept)
        if not self.prompts or (args.eval_n and not self.eval_prompts):
            raise ValueError("Brak promptow train/val po zastosowaniu limitu dlugosci")
        self.rng = random.Random(args.seed)
        self.order, self.pos = [], 0

    def _next_prompts(self, n):
        out = []
        while len(out) < n:
            if self.pos >= len(self.order):
                self.order = list(range(len(self.prompts)))
                self.rng.shuffle(self.order)
                self.pos = 0
            out.append(self.prompts[self.order[self.pos]])
            self.pos += 1
        return out

    def generate(self, prompts, seed=None, top16=False):
        a = self.args
        ids = [render_prompt_ids(self.tok, p["messages"], False) for p in prompts for _ in range(a.samples)]
        started = time.monotonic()
        print(f"ROLLOUT start: {len(ids)} odpowiedzi -> SGLang", flush=True)
        sp = {
            "temperature": a.temperature,
            "top_p": 1.0,
            "max_new_tokens": a.max_new_tokens,
            "stop_token_ids": [self.im_end],
        }
        if seed is not None:
            sp["sampling_seed"] = seed
        payload = {"input_ids": ids, "sampling_params": sp, "return_logprob": True}
        if top16:
            payload["top_logprobs_num"] = 16
        res = post(a.sglang + "/generate", payload)
        if len(res) != len(ids):
            raise ValueError("SGLang zwrocil niepelna liczbe odpowiedzi")
        seqs = []
        for prompt_ids, r in zip(ids, res):
            lp = r["meta_info"]["output_token_logprobs"]  # [(logprob, token_id, tekst)]
            out_ids = [t[1] for t in lp]
            if not out_ids:
                raise ValueError("Pusta odpowiedz SGLanga zmniejszylaby globalny batch; przerywam krok")
            seqs.append(
                {
                    "ids": prompt_ids + out_ids,
                    "start": len(prompt_ids),
                    "s_logp": [t[0] for t in lp],
                    "finish": (r["meta_info"].get("finish_reason") or {}).get("type"),
                }
            )
            if top16:
                seqs[-1]["top16"] = rollout_top16(r["meta_info"], len(out_ids))
        if not seqs:
            raise ValueError("SGLang nie wygenerowal zadnych tokenow odpowiedzi")
        if any(len(s["ids"]) > a.max_seq_len for s in seqs):
            raise ValueError("SGLang przekroczyl limit dlugosci sekwencji")
        self.generate_seconds = time.monotonic() - started
        print(f"ROLLOUT done: {len(seqs)} odpowiedzi, {self.generate_seconds:.1f}s", flush=True)
        return seqs

    def batch(self):
        return self.generate(self._next_prompts(self.args.prompts_per_step), top16=self.args.objective in ("link-top16", "link-v2"))


def kl_stats(seqs):
    """Reverse KL(uczen || nauczyciel) z logprobow wylosowanych tokenow (rollouty z t=1)."""
    parts = [np.asarray(s["s_logp"]) - np.asarray(s["t_logp"]) for s in seqs if s.get("s_logp")]
    if not parts:
        return {}
    d = np.concatenate(parts)
    return {
        "kl_k1": float(d.mean()),
        "kl_k3": float((np.exp(-d) - 1 + d).mean()),
        "kl_seq": float(d.sum() / len(seqs)),
    }


# ---------------------------------------------------------------- model


def build_model(args, device):
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        args.student, dtype=torch.bfloat16, attn_implementation=args.attn, trust_remote_code=True
    )
    if args.parallel in ("pp6", "pp8"):
        cuts = pipeline.PP8_CUTS if args.parallel == "pp8" else pipeline.CUTS
        pipeline.partition(model, dist.get_rank(), args, cuts)
    model.to(device)
    patch_model(model, chunk_tokens=args.moe_chunk_tokens)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(
            not (
                (args.objective in ("link", "link-v3") and name.startswith(("lm_head", "model.norm.")))
                or ".mlp.gate.weight" in name
            )
        )
    # Keep training mode for activation checkpointing, but disable dropout so
    # training representations and rollout policy do not differ due to dropout.
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
        for attr in ("attention_dropout", "hidden_dropout", "dropout"):
            if isinstance(getattr(module, attr, None), float):
                setattr(module, attr, 0.0)
    if args.parallel in ("pp6", "pp8"):
        for _, block in moe_blocks(model):
            block.gate.float()
        return model
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)

    # FP32 masters with BF16 forward / FP32 reduce. Frozen head is outside
    # decoder FSDP and is used only by the separate rollout server.
    def trainable(m):
        return any(p.requires_grad for p in m.parameters())

    for layer in model.model.layers:
        if trainable(layer):
            layer.float()
        fully_shard(layer, mp_policy=mp, reshard_after_forward=True)
        # Bound transient all-gather buffers on 24 GiB cards.
        layer.set_modules_to_forward_prefetch([])
        layer.set_modules_to_backward_prefetch([])
    if trainable(model.get_input_embeddings()):  # w Bailingu: model.word_embeddings
        model.get_input_embeddings().float()

    fully_shard(model.model, mp_policy=mp, reshard_after_forward=True)
    model.model.set_modules_to_forward_prefetch([])
    model.model.set_modules_to_backward_prefetch([])
    return model


def export_hf(model, out_dir, src_dir, pp_control=None):
    """Pelne wagi (wszystkie rangi wolaja) -> rank 0 zapisuje katalog HF ladowalny przez SGLang/HF."""
    from safetensors.torch import save_file

    sd = {}
    tensors = (
        pipeline.stream(model, next(model.parameters()).device, pp_control, export=True)
        if pp_control is not None
        else ((name, checkpoint_tensor(name, tensor)) for name, tensor in model.state_dict().items())
    )
    for name, full in tensors:
        if dist.get_rank() == 0:
            sd.update({key: value.contiguous() for key, value in hf_views(name, full.cpu())})
        del full
    if dist.get_rank() != 0:
        return
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in Path(src_dir).iterdir():  # config, tokenizer, remote code - bez wag i indeksu
        if f.is_file() and (
            f.suffix in (".json", ".py", ".jinja", ".model", ".txt")
            and f.name not in ("args.json", "training_summary.json")
            and not f.name.endswith(".safetensors.index.json")
        ):
            shutil.copy2(f, out_dir / f.name)
    tmp = out_dir / "model.safetensors.tmp"
    save_file(sd, str(tmp), metadata={"format": "pt"})
    os.replace(tmp, out_dir / "model.safetensors")


# ---------------------------------------------------------------- petla


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--student", required=True)
    p.add_argument("--link")
    p.add_argument("--parallel", choices=["fsdp2", "pp6"], default="fsdp2")
    p.add_argument("--objective", choices=["link", "poweropd", "link-poweropd", "link-top16", "link-v2", *pipeline.WHITE], default="link")
    for term, default in [("hidden", 8.), ("attention", 6.), ("ffn", 25.), ("embedding", 50.), ("head", 50.)]:
        p.add_argument(f"--{term}-weight", type=float, default=default)
    p.add_argument("--relation-anchors", type=int, default=1024)
    p.add_argument("--relation-active", type=int, default=2048)
    p.add_argument("--warmup-steps", type=int)
    p.add_argument("--top16-weight", type=float, default=1.0)
    p.add_argument("--balance-gradients", action="store_true")
    p.add_argument("--balance-shares", nargs=3, type=float, default=[0.85, 0.10, 0.05],
                   metavar=("LINK", "POWER", "SFT"))
    p.add_argument("--balance-interval", type=int, default=10)
    p.add_argument("--balance-ema", type=float, default=0.95)
    p.add_argument("--warm-start", action="store_true", help="LINK v4 weights, fresh optimizer")
    p.add_argument("--published-run", help="Original v0.5 run with upload receipt and gradient history")
    p.add_argument("--replay-dir")
    p.add_argument("--replay-batch", type=int, default=8)
    p.add_argument("--replay-weight", type=float, default=0.2)
    p.add_argument("--var-curriculum", choices=("var", "spectrum", "cov", "corr", "bw"))
    p.add_argument("--geometry-only", choices=("geo_corr", "geo_var", "geo_cov"))
    p.add_argument("--equal-geometry", action="store_true")
    p.add_argument("--geo-cov-weight", type=float, default=0.1)
    p.add_argument("--fixed-nll-factor", type=float, default=1.35)
    p.add_argument("--save-on-early-stop", action="store_true")
    p.add_argument("--geo-weight", type=float, default=0.02)
    p.add_argument("--power-alpha", type=float, default=10.0)
    p.add_argument("--power-weight", type=float, help="Defaults to 0.001 for link-v3-poweropd, 1 otherwise")
    p.add_argument("--opd-logit-chunk", type=int, default=128)
    p.add_argument("--edge-chunk", type=int, default=4)
    p.add_argument("--norm-weight", type=float, default=0.1)
    p.add_argument("--delta-weight", type=float, default=0.5)
    p.add_argument("--prompts", required=True, help="JSONL z prompts.py (split=train).")
    p.add_argument("--eval-prompts", help="JSONL z promptami val (domyslnie split=val z --prompts).")
    p.add_argument("--out", required=True)
    p.add_argument("--sglang", default="http://127.0.0.1:30000")
    p.add_argument("--teacher", default="http://127.0.0.1:30100")
    p.add_argument("--sync-bucket-mb", type=int, default=64)
    p.add_argument("--sync-port", type=int, default=0, help="Port grupy aktualizacji; 0 = wolny port.")
    p.add_argument("--steps", type=int, default=90)
    p.add_argument("--global-batch-size", type=int, help="Liczba odpowiedzi na krok; domyslnie 256.")
    p.add_argument(
        "--prompts-per-step",
        type=int,
        help="Alternatywnie: liczba promptow przed pomnozeniem przez samples.",
    )
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--max-seq-len", type=int, default=2048, help="Twardy limit prompt + odpowiedz.")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--warmup", type=float, default=0.03)
    p.add_argument(
        "--lr-schedule",
        choices=["constant", "cosine"],
        default="constant",
        help="Po warmup: staly LR (domyslnie) lub cosine decay.",
    )
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument(
        "--micro-tokens",
        type=int,
        default=65536,
        help="Tokeny (z paddingiem) na mikrobatch; wejscie ekspertow to x32 tyle wierszy.",
    )
    p.add_argument(
        "--micro-sequences",
        type=int,
        help="Maks. sekwencji na forward; reszta przez akumulacje.",
    )
    p.add_argument(
        "--moe-chunk-tokens",
        type=int,
        default=256,
        help="Limit tokenow w pojedynczym grouped GEMM; 0 = bez podzialu.",
    )
    p.add_argument(
        "--grad-ckpt",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Gradient checkpointing warstw (domyslnie wlaczony).",
    )
    p.add_argument("--attn", default="sdpa")
    p.add_argument("--eval-every", type=int, default=15)
    p.add_argument("--eval-n", type=int, default=200)
    p.add_argument("--no-checkpoints", action="store_true", help="Pomin wszystkie eksporty wag, w tym rolling i ostatni krok.")
    p.add_argument("--save-every", type=int, default=90, help="Stale eksporty HF; dodatkowo ostatni krok.")
    p.add_argument(
        "--rolling-save-every", type=int, default=15, help="Zastepowany checkpoint samych wag; 0 = wylacz."
    )
    p.add_argument(
        "--keep-checkpoints", type=int, default=0, help="Retencja stalych eksportow HF; 0 = wszystkie."
    )
    p.add_argument("--control-timeout-minutes", type=int, default=120)
    p.add_argument("--wandb-project", help="Wlacza logowanie metryk do W&B.")
    p.add_argument("--wandb-entity")
    p.add_argument("--wandb-name")
    p.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="online")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    pp = args.parallel == "pp6"
    v4 = args.objective == "link-v4"
    if args.balance_gradients and (not v4 or args.balance_interval < 1
                                   or not 0 <= args.balance_ema < 1):
        p.error("Gradient balancing requires link-v4, positive interval and EMA in [0,1)")
    if args.equal_geometry and not args.balance_gradients:
        p.error("--equal-geometry requires --balance-gradients")
    no_power = args.balance_gradients and args.balance_shares[1] == 0
    if args.published_run and not (args.warm_start and args.var_curriculum):
        p.error("--published-run requires --warm-start and --var-curriculum")
    if args.var_curriculum and (not no_power or args.equal_geometry or args.geometry_only
                                or args.balance_interval != 1 or (args.warm_start and not args.published_run)):
        p.error("--var-curriculum requires balanced LINK/SFT, interval 1, no other geometry mode")
    if args.geometry_only and (not no_power or args.equal_geometry):
        p.error("--geometry-only requires balanced LINK/SFT with zero PowerOPD share and no --equal-geometry")
    if no_power:
        if args.equal_geometry or args.power_weight not in (0, None):
            p.error("Zero PowerOPD share conflicts with equal geometry or a positive power weight")
        args.power_weight = 0.
    if args.warm_start and not v4:
        p.error("--warm-start requires link-v4")
    start_step, initial = 0, {}
    if v4:
        from link_v4 import replay_data, stop_reason, checkpoint_budget, warm_start
        from sft_pp8 import batch as replay_batch
        if not (0 <= args.geo_cov_weight < np.inf and 1 < args.fixed_nll_factor < np.inf):
            p.error("Expected nonnegative covariance weight and finite NLL factor above 1")
        if not (args.replay_dir and args.eval_n > 0 and args.replay_batch > 0
                and 0 < args.replay_weight < np.inf and 0 < args.geo_weight < np.inf):
            p.error("LINK v4 requires --replay-dir, evaluation and positive batch and weights")
    if args.power_weight is None:
        args.power_weight = 0.001 if args.objective == "link-v3-poweropd" else 1.0
    if args.warmup_steps is not None and args.warmup_steps < 0:
        p.error("Invalid warmup steps")
    if args.objective == "link-v2":
        args.delta_weight = 0.
        if args.relation_anchors < 2 or args.relation_active < 0 or any(
            not 0 <= getattr(args, term + "_weight") < np.inf
            for term in ("hidden", "attention", "ffn", "embedding", "head")
        ):
            p.error("Invalid v2 settings")
    if args.micro_sequences is None:
        args.micro_sequences = 8 if pp else 32
    if not pp and args.objective != "link":
        p.error("Token OPD requires --parallel pp6 in this trainer")
    if args.objective != "poweropd" and not args.link:
        p.error("Link requires --link")
    if not ((no_power or 0 < args.power_weight < np.inf) and 0 < args.power_alpha < np.inf and args.opd_logit_chunk > 0):
        p.error("Invalid PowerOPD configuration")
    if not 0 < args.top16_weight < np.inf:
        p.error("Invalid top16-weight")
    if args.edge_chunk < 1 or not 0 <= args.delta_weight <= 1 or not 0 <= args.norm_weight < np.inf:
        p.error("Invalid chunk or Link loss weights")
    try:
        args.prompts_per_step, args.global_batch_size = resolve_batch_size(
            args.global_batch_size, args.prompts_per_step, args.samples
        )
    except ValueError as exc:
        p.error(str(exc))
    if not 0 < args.max_new_tokens < args.max_seq_len <= args.micro_tokens:
        p.error("Wymagane: 0 < max-new-tokens < max-seq-len <= micro-tokens")
    if (
        min(
            args.steps,
            args.prompts_per_step,
            args.samples,
            args.eval_every,
            args.save_every,
            args.control_timeout_minutes,
            args.micro_sequences,
            args.sync_bucket_mb,
        )
        < 1
        or min(args.eval_n, args.keep_checkpoints, args.moe_chunk_tokens, args.rolling_save_every) < 0
    ):
        p.error("Nieprawidlowe liczby krokow, promptow lub checkpointow")
    if not 0 <= args.warmup < 1:
        p.error("warmup musi byc w przedziale [0, 1)")
    if args.temperature != 1.0:
        p.error("Estymatory KL wymagaja rolloutow z --temperature 1.0")

    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    # Do NOT bind device_id: c10d would then split this communicator when rank 0
    # creates the independent serving group, waiting forever for the other ranks.
    # set_device above and the immediate tensor collective still verify NCCL early.
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    probe = torch.ones(1, device=device)
    dist.all_reduce(probe)
    if probe.item() != world:
        raise RuntimeError("Niepoprawny wynik poczatkowej kontroli NCCL")
    # Dlugie rollouty i ewaluacja czekaja na CPU, bez wiszacych kolektywow NCCL.
    control = dist.new_group(backend="gloo", timeout=timedelta(minutes=args.control_timeout_minutes))

    def rank0_call(fn):
        result = [None]
        if rank == 0:
            try:
                result[0] = (True, fn())
            except Exception as exc:
                result[0] = (False, f"{type(exc).__name__}: {exc}")
        dist.broadcast_object_list(result, src=0, group=control)
        ok, value = result[0]
        if not ok:
            raise RuntimeError(value)
        return value

    if not pp and args.global_batch_size < world:
        p.error("Global batch must cover each training rank")
    if pp and world != 6:
        p.error("PP6 requires six training processes")
    if args.objective in pipeline.WHITE:
        import link_v3
        start = dist.get_rank()
        link = link_v3.load(args.link, "student", device, stage=pipeline.CUTS[start:start+2])
        if link["depth"] != pipeline.CUTS[-1]:
            raise ValueError("Wrong student depth for PP6")
    elif args.objective == "poweropd":
        link = {"digest": "poweropd"}
    else:
        link = load_link(args.link, "student", device, components=args.objective == "link-v2")

    def verify():
        if args.objective == "poweropd":
            return link["digest"]
        data = torch.load(args.link, map_location="cpu", weights_only=True, mmap=args.objective in pipeline.WHITE)
        if not args.warm_start and data["identity"]["student"] != identity(args.student):
            raise ValueError("Adapter belongs to a different student")
        return link["digest"]

    args.link_digest = rank0_call(verify)
    if args.link_digest != link["digest"]:
        raise RuntimeError("Adapter mismatch between ranks")
    if args.warm_start:
        def restore():
            data = torch.load(args.link, map_location="cpu", weights_only=True, mmap=True)
            return warm_start(args, data["identity"]["student"], args.link_digest)
        start_step, initial = rank0_call(restore)
        log0(f"Warm start {start_step}, fresh AdamW and LR warmup")
    torch.manual_seed(args.seed)
    out = Path(args.out)

    def prepare_output():
        out.mkdir(parents=True, exist_ok=True)
        if (out / "args.json").exists() or (out / "metrics.jsonl").exists():
            raise ValueError(f"Katalog {out} zawiera poprzedni trening; wybierz nowy --out (brak resume)")
        (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    rank0_call(prepare_output)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.student)
    if args.objective == "link-v2":
        link["vocab"] = sorted(set(tok.get_vocab().values()) - set(tok.all_special_ids))
        if args.relation_anchors > len(link["vocab"]):
            raise ValueError("Not enough shared token IDs")
        log0(f"v2 H={args.hidden_weight} A={args.attention_weight} local_FFN={args.ffn_weight} "
             f"embedding={args.embedding_weight} head={args.head_weight} delta=off")
    model = build_model(args, device)
    pairs = pipeline.masters(model) if pp else []
    params = [m for _, m in pairs] if pp else [p for p in model.parameters() if p.requires_grad]
    balance = None
    if args.balance_gradients:
        from grad_balance import BlockBalance
        balance = BlockBalance(model, pairs, args.balance_interval, args.balance_ema,
                               shares=args.balance_shares, start_step=start_step)
        if args.published_run:
            balance.restore_history(Path(args.published_run) / "metrics.jsonl")
            log0(f"Recovered balance EMA and Var window through step {start_step}")
        log0(f"Block targets {balance.targets}, head/norm {balance.output}, "
             f"EMA={args.balance_ema}, interval={args.balance_interval}, first={start_step+1}")
    n_train = sum(p.numel() for p in params)  # DTensor: numel globalny
    if pp:
        total = torch.tensor(n_train, device=device)
        dist.all_reduce(total)
        n_train = int(total)
    log0(f"world {world}, trainable parameters {n_train / 1e9:.2f}B")
    if args.objective == "link-v3-poweropd":
        log0(f"pp6 White Conditional + PowerOPD (block 16, final norm, LM head), frozen routers, "
             f"alpha={args.power_alpha}, power_weight={args.power_weight}, anchors={link['count']}, digest={args.link_digest}")
    elif args.objective == "link-v3":
        log0(f"pp6 White Conditional, local backward, frozen head/norm/routers, anchors={link['count']}, digest={args.link_digest}")
    elif args.objective in ("link-top16", "link-v2"):
        log0(f"pp6 objective={args.objective}, student support, reverse KL weight={args.top16_weight}, trainable LM head + final norm, frozen routers, digest={args.link_digest}")
    else:
        log0(
            f"{args.parallel} objective={args.objective}, frozen routers, alpha={args.power_alpha}, power_weight={args.power_weight}, digest={args.link_digest}"
        )
    log0(
        f"global batch {args.global_batch_size} odpowiedzi = {args.prompts_per_step} promptow x {args.samples}; "
        f"{world} rang treningu, micro-sequences={args.micro_sequences}, akumulacja gradientow"
    )
    opt = torch.optim.AdamW(
        params, lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay, foreach=False
    )
    warm = args.warmup_steps if args.warmup_steps is not None else int(args.warmup * args.steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_multiplier(s, warm, args.steps, args.lr_schedule)
    )

    # obciazenie ekspertow: histogram wyborow routera na warstwe
    load = {}

    def gate_hook(name):
        def hook(_m, _i, o):
            load[name] = load.get(name, 0) + torch.histc(
                o[0].int(), bins=_m.num_experts, min=0, max=_m.num_experts - 1
            )

        return hook

    for name, block in moe_blocks(model):
        block.gate.register_forward_hook(gate_hook(name))

    ro = None

    def setup_rollouts():
        nonlocal ro
        ro = Rollouts(args, tok)
        if start_step:
            ro._next_prompts(start_step * args.prompts_per_step)

    rank0_call(setup_rollouts)
    replay = None
    if v4:
        def setup_replay():
            nonlocal replay
            replay, validation = replay_data(args)
            return validation

        fixed = rank0_call(setup_replay)
        log0(f"Global PP6 backward, geometry={args.geo_weight}, replay={args.replay_batch} "
             f"weight={args.replay_weight}, fixed eval={len(fixed)}")

        def replay_rows(step):
            start = (step - 1) * args.replay_batch
            return [replay[i % len(replay)] for i in range(start, start + args.replay_batch)]

    sender = None

    def setup_sync():
        nonlocal sender
        sender = ServingSync(args.sglang, args.sync_bucket_mb, args.sync_port)

    rank0_call(setup_sync)
    log0("SYNC PROBE start: unchanged model.norm.weight -> SGLang (NCCL)")

    def update_serving(names=None):
        if pp:
            return pipeline.sync(model, sender, rank0_call, device, control, names)
        return sync_model(model, sender, rank0_call, names=names)

    update_serving(["model.norm.weight"])
    log0("SYNC PROBE OK")
    metrics_f = open(out / "metrics.jsonl", "a") if rank == 0 else None
    wb = None
    charts = TrainingCharts([])

    def setup_wandb():
        nonlocal wb
        if args.wandb_project:
            import wandb

            wb = wandb.init(
                project=args.wandb_project,
                entity=args.wandb_entity,
                name=args.wandb_name or out.name,
                config=vars(args),
                dir=str(out),
                mode=args.wandb_mode,
            )
            wb.define_metric("optimizer_step")
            wb.define_metric("train/*", step_metric="optimizer_step")
            wb.define_metric("eval/*", step_metric="optimizer_step")
            wb.define_metric("charts/*", step_metric="optimizer_step")

    rank0_call(setup_wandb)

    def record(m):
        metrics_f.write(json.dumps(m) + "\n")
        metrics_f.flush()
        if wb is not None:
            values = charts.update(m)
            if (
                m.get("eval")
                or m["step"] == 1
                or m["step"] % args.eval_every == 0
                or m["step"] == args.steps
            ):
                import wandb

                values.update(charts.plots(wandb.plot))
            wb.log(values)

    def evaluate(step):
        if not args.eval_n:
            return
        seqs = rank0_call(
            lambda: request(
                args.teacher,
                ro.generate(ro.eval_prompts[: args.eval_n], seed=12345),
                link["digest"],
                targets=False,
            )
        )
        if v4:
            fixed_nll = replay_batch(model, fixed, device, args, False)["loss"]

        def report():
            m = {
                "step": step,
                "eval": True,
                **kl_stats(seqs),
                "len": float(np.mean([len(s["ids"]) - s["start"] for s in seqs])),
                "truncated": float(np.mean([s["finish"] == "length" for s in seqs])),
            }
            reason = None
            if v4:
                blank = sum(not tok.decode(s["ids"][s["start"]:], skip_special_tokens=True).strip()
                            for s in seqs)
                m.update(fixed_nll=fixed_nll, blank_fraction=blank / len(seqs))
                if step == 0:
                    initial.update(m)
                m["fixed_nll_limit"] = initial["fixed_nll"] * args.fixed_nll_factor
                reason = stop_reason(initial, m, args.fixed_nll_factor)
                if reason:
                    (out / "early_stop.json").write_text(json.dumps(dict(reason=reason, metrics=m)))
            print("EVAL", json.dumps(m), flush=True)
            record(m)
            return reason

        reason = rank0_call(report)
        if reason:
            if args.save_on_early_stop and not args.no_checkpoints and step > start_step:
                diagnostic = out / f"early_stop_{step:05d}"
                rank0_call(lambda: checkpoint_budget(out, args.student, False))
                export_hf(model, diagnostic, args.student, control)
                rank0_call(lambda: (diagnostic / "checkpoint_complete").touch())
                log0(f"Diagnostic checkpoint {diagnostic}")
            raise RuntimeError(f"Early stop at step {step}: {reason}")

    evaluate(start_step)
    for step in range(start_step + 1, args.steps + 1):
        torch.cuda.reset_peak_memory_stats(device)
        alloc_retries_start = torch.cuda.memory_stats(device).get("num_alloc_retries", 0)
        t0 = time.time()
        log0(f"STEP {step}/{args.steps}: rollout + teacher, global batch={args.global_batch_size}")
        seqs = rank0_call(lambda: ro.batch())
        log0(f"STEP {step}: batch odebrany przez rangi; {args.parallel}")
        t_roll = time.time() - t0
        if len(seqs) != args.global_batch_size:
            raise ValueError("Incomplete training batch")
        n_tok = sum(len(s["ids"]) - s["start"] for s in seqs)
        args.current_step = step
        load.clear()

        def progress(k, count):
            if rank == 0 and (k == 1 or k == count):
                torch.cuda.synchronize(device)
                log0(f"STEP {step}: TRAIN microbatch {k}/{count}, elapsed={time.time() - t0:.1f}s")

        extra = {}
        if balance:
            extra = dict(balance=balance, rows=rank0_call(lambda: replay_rows(step)))
        stats = (pipeline.run_batch if pp else run_batch)(
            model, seqs, link, args, device, progress, control, **extra
        )
        t_roll += stats.pop("teacher_seconds")
        if v4 and not balance:
            rows = rank0_call(lambda: replay_rows(step))
            ce = replay_batch(model, rows, device, args, True, weight=args.replay_weight)
            stats.update(replay_nll=ce["loss"], replay_targets=ce["targets"],
                         replay_weighted=args.replay_weight * ce["loss"])
            stats["loss"] += stats["replay_weighted"]
        log0(f"STEP {step}: OPTIMIZER start")
        grad_norm = (
            pipeline.clip(params, args.grad_clip)
            if pp
            else torch.nn.utils.clip_grad_norm_(params, args.grad_clip, error_if_nonfinite=True)
        )
        used_lr = opt.param_groups[0]["lr"]
        opt.step()
        with torch.no_grad():
            for param, master in pairs:
                param.copy_(master)
        sched.step()
        opt.zero_grad(set_to_none=True)
        expert = None
        if pp and getattr(model.config, "num_experts", 0):
            expert = torch.zeros(model.config.num_hidden_layers, model.config.num_experts, device=device)
            for name, v in load.items():
                expert[int(name.split(".")[2]) + model.offset] = v
            dist.all_reduce(expert)
            expert = expert[expert.sum(1) > 0]
        elif load:
            expert = torch.stack([v for _, v in sorted(load.items())]).float()
            dist.all_reduce(expert)
        torch.cuda.synchronize(device)
        t_train = time.time() - t0 - t_roll

        t1 = time.time()
        log0(f"STEP {step}: SYNC start (NCCL)")
        sync_metrics = update_serving()
        log0(f"STEP {step}: SYNC done")
        t_sync = time.time() - t1
        memory = torch.tensor(
            [
                torch.cuda.max_memory_allocated(device),
                torch.cuda.max_memory_reserved(device),
                torch.cuda.memory_stats(device).get("num_alloc_retries", 0) - alloc_retries_start,
            ],
            device=device,
            dtype=torch.float64,
        )
        dist.all_reduce(memory, op=dist.ReduceOp.MAX)

        if rank == 0:
            m = {
                "step": step,
                **stats,
                "grad_norm": float(grad_norm),
                "lr": used_lr,
                "tokens": n_tok,
                **kl_stats(seqs),
                "len": n_tok / len(seqs),
                "truncated": float(np.mean([s.get("finish") == "length" for s in seqs])),
                "t_rollout": round(t_roll, 1),
                "t_train": round(t_train, 1),
                "t_sync": round(t_sync, 1),
            }
            if expert is not None:
                share = expert / expert.sum(1, keepdim=True)
                m.update(
                    expert_max_share=float(share.max(1).values.mean() * share.shape[1]),
                    experts_unused=float((expert == 0).float().sum(1).mean()),
                )
            m.update(sync_metrics)
            m.update(t_generate=ro.generate_seconds, t_teacher=t_roll - ro.generate_seconds)
            m.update(
                {
                    "sequences": len(seqs),
                    "microbatches_per_rank": stats["microbatches_per_rank"],
                    "peak_allocated_gib": float(memory[0] / 1024**3),
                    "peak_reserved_gib": float(memory[1] / 1024**3),
                }
            )
            m["alloc_retries_max"] = int(memory[2])
            print(json.dumps({k:v for k,v in m.items() if not k.startswith("balance/")}), flush=True)
            record(m)
        if step % args.eval_every == 0 or step == args.steps:
            evaluate(step)
        if args.no_checkpoints:
            continue
        permanent = step % args.save_every == 0 or step == args.steps
        rolling_due = args.rolling_save_every and step % args.rolling_save_every == 0
        if v4 and (rolling_due or permanent):
            rolling_due = rolling_due and not permanent
            if not rank0_call(lambda: checkpoint_budget(out, args.student, rolling_due)):
                log0(f"Skipping rolling checkpoint {step} to reserve final export space")
                rolling_due = False
        if rolling_due:
            rolling = out / "rolling"
            export_hf(model, rolling / f".step_{step:05d}.tmp", args.student, control if pp else None)
            rank0_call(lambda: publish_rolling_checkpoint(rolling, step))
            log0(f"rolling checkpoint {rolling / 'latest'} (step {step}, weights only)")
        if permanent:
            export_hf(model, out / f"step_{step:05d}", args.student, control if pp else None)

            def finish_checkpoint():
                (out / f"step_{step:05d}" / "checkpoint_complete").touch()
                prune_checkpoints(out, args.keep_checkpoints)

            rank0_call(finish_checkpoint)
            log0(f"checkpoint {out / f'step_{step:05d}'}")
    rank0_call(sender.close if sender is not None else lambda: None)
    if rank == 0:
        metrics_f.close()
        if wb is not None:
            wb.finish()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
