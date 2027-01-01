"""Poziomka Link v0.2 on Olmicro. Calibration and on-policy training."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.distributed as dist
from train import rollout

sys.path.append(str(Path(__file__).resolve().parents[1]))
from calibration import calibrate  # noqa: E402
from features import capture, targets_for  # noqa: E402
from geometry import load_link  # noqa: E402
from link_v2 import components, relation, relation_loss, sample_ids, table  # noqa: E402
from opd_loss import top16_loss  # noqa: E402

SIGNALS = ("hidden", "delta", "attention", "ffn")
OPTIONS = dict(
    hidden_weight=8.0,
    attention_weight=6.0,
    ffn_weight=25.0,
    norm_weight=0.1,
    edge_chunk=4,
    relation_anchors=1024,
    relation_active=2048,
    embedding_weight=50.0,
    head_weight=50.0,
    dim=256,
    channel=8,
    epsilon=0.05,
    gap_weight=1.0,
    batch_tokens=4096,
)


def training_ids(order, reserved, count):
    keep = torch.ones(len(order), dtype=torch.bool)
    keep[reserved] = False
    ids = order[keep[order]][:count]
    if len(ids) != count:
        raise ValueError("Insufficient prompts outside the Dolma holdout")
    return ids


def records(ids, mask, calibration=False):
    start = ids.size(1) - mask.size(1)
    result = []
    for row, n in zip(ids.tolist(), mask.sum(1).tolist(), strict=True):
        # Causal forward with equal widths; positions after the first EOS
        # are never selected for statistics, gradients or vocabulary samples.
        k = min(n, 64) if calibration else n
        positions = [start + ((2 * i + 1) * n) // (2 * k) for i in range(k)]
        result.append(dict(ids=row, start=start, positions=positions))
    return result


@torch.no_grad()
def prepare(student, teacher, windows, a, rank, world):
    from tokenizers import Tokenizer

    student.eval()
    device = next(student.parameters()).device
    rows = []
    for idx, part in enumerate(windows[: a.calibration][rank::world].split(32)):
        if rank == 0:
            print(
                "Link calibration rollouts",
                idx * 32 * world,
                "/",
                a.calibration,
                flush=True,
            )
        ids, mask = rollout(
            student, part[:, : a.prefix].to(device, torch.long), a.response
        )
        rows.extend(records(ids, mask, True))
    groups = [None] * world if rank == 0 else None
    dist.gather_object(rows, groups, dst=0)
    path = a.out / "components.pt"
    if rank == 0:
        rows = [r for group in zip(*groups, strict=True) for r in group]
        cut = int(0.8 * len(rows))
        opt = SimpleNamespace(
            **OPTIONS, work_device=device, student_device=device, teacher_device=device
        )
        link, report = calibrate(
            student, teacher, rows[:cut], rows[cut:], {}, opt, signals=SIGNALS
        )
        torch.save(link, path)
        del link
        (a.out / "plans.json").write_text(json.dumps(report, allow_nan=False))
        print(
            "Link weighted cosines",
            {k: report[k]["weighted_cos"] for k in SIGNALS},
            flush=True,
        )
    dist.barrier()
    tok = Tokenizer.from_file(str(a.root / "teacher/tokenizer.json"))
    special = {i for i, t in tok.get_added_tokens_decoder().items() if t.special}
    vocab = sorted(set(tok.get_vocab().values()) - special)
    return Link(
        student,
        load_link(path, "student", device, components=True),
        load_link(path, "teacher", device, components=True),
        vocab,
    )


def endpoint_ids(rows, support, vocab, opts, seed):
    active = dict(
        embedding=sorted({i for r in rows for i in r["ids"][: r["positions"][-1] + 1]}),
        head=support.unique().tolist(),
    )
    groups = [active]
    if dist.is_initialized():
        groups = [None] * dist.get_world_size()
        dist.all_gather_object(groups, active)
    seqs = [dict(ids=g["embedding"], top16=[g["head"]]) for g in groups]
    return {
        name: sample_ids(
            seqs, name, vocab, opts.relation_anchors, opts.relation_active, seed
        )
        for name in active
    }


class Link(torch.nn.Module):
    def __init__(
        self,
        student,
        left,
        right,
        vocab,
        options=OPTIONS,
        *,
        d48_mode=None,
        d48_weight=1.0,
        d50_a=False,
        ablation=None,
    ):
        super().__init__()
        self.d48_mode, self.d48_weight = d48_mode, d48_weight
        if d50_a and d48_mode != "channels":
            raise ValueError("D50-A requires Channels")
        self.ablation = ablation
        self.d50_a = d50_a
        self.student = student
        student.offset = 0
        student.lm_head.opd_chunk_tokens = 128
        self.left, self.right, self.vocab = left, right, vocab
        self.opts = SimpleNamespace(**options)

    def forward(
        self,
        teacher,
        ids,
        mask,
        candidates,
        seed,
        *,
        audit_terms=False,
        raw_terms=False,
        samples=None,
    ):
        device = ids.device
        rows = records(ids, mask)
        b, j = mask.nonzero(as_tuple=True)
        pos = j + rows[0]["start"] - 1
        support = candidates[b, j]
        if samples is None:
            samples = endpoint_ids(rows, support, self.vocab, self.opts, seed)
        if self.d50_a and self.left.get("link06_mode") in ("d57-b", "d57-channels"):
            import d56
            import d48

            channels = self.left["link06_mode"] == "d57-channels"
            with torch.no_grad():
                ts, ta, last, _ = capture(teacher, rows, device, retain_states=channels)
            states, aux, h, _ = capture(
                self.student, rows, device, retain_states=channels
            )
            cross = d56.cross_loss(
                h[b, pos],
                last[b, pos],
                table(self.student, "head"),
                table(teacher, "head"),
                samples["head"],
            )
            geom = cross.new_zeros(())
            if channels:
                geom, _ = d48.geometry(
                    "channels",
                    states,
                    aux,
                    ts,
                    ta,
                    self.left,
                    self.right,
                    ablation="pca-random",
                )
            if raw_terms:
                return geom, cross
            if audit_terms:
                return geom, d56.CROSS_WEIGHT * cross
            return self.finish(
                teacher,
                mask,
                geom,
                d56.CROSS_WEIGHT * cross,
                {"cross_relative_mse": cross.detach()},
                {},
            )
        if self.d50_a and "bank" in self.left:
            import link06

            import d48

            mode = self.left["link06_mode"]
            with torch.no_grad():
                ts, ta, last, _ = capture(teacher, rows, device)
                target = last[b, pos + 1].float()
            states, aux, h, _ = capture(self.student, rows, device)
            if mode in ("c", "d55-c", "d56-a", "d56-b", "d56-c"):
                geom, _ = d48.geometry(
                    "channels",
                    states,
                    aux,
                    ts,
                    ta,
                    self.left,
                    self.right,
                    ablation="wide1024" if mode == "d56-a" else "pca-random",
                )
            else:
                geom = link06.hidden_loss(states, ts, self.left, self.right)
            if mode == "b":
                norm = d48.distance(
                    h[b, pos + 1].float(), target, (), self.left["channel"]
                )
            else:
                norm = link06.distance(
                    link06.profile(h[b, pos + 1], self.left, len(states) - 1),
                    link06.profile(target, self.right, len(ts) - 1),
                    (),
                )
            stats = {"final_norm_distance": norm.detach()}
            if mode == "d56-b":
                import d56

                cross = d56.cross_loss(
                    h[b, pos],
                    last[b, pos],
                    table(self.student, "head"),
                    table(teacher, "head"),
                    samples["head"],
                )
                stats["cross_relative_mse"] = cross.detach()
                norm = norm + d56.CROSS_WEIGHT * cross
            elif mode == "d56-c":
                with torch.no_grad():
                    original = {"bank": [self.left["original_final"]]}
                    stats["original_final_distance"] = link06.distance(
                        link06.profile(h[b, pos + 1], original, 0),
                        link06.profile(target, self.right, len(ts) - 1),
                        (),
                    )
            return self.finish(
                teacher,
                mask,
                geom,
                norm,
                stats,
                {"head": samples["head"]},
            )
        if self.d50_a:
            import d48

            # Match the final RMSNorm on the same response positions as Channels.
            with torch.no_grad():
                ts, ta, last, _ = capture(teacher, rows, device, extras=True)
                target = last[b, pos + 1].float()
            states, aux, h, _ = capture(self.student, rows, device, extras=True)
            geom, stats = d48.geometry(
                "channels",
                states,
                aux,
                ts,
                ta,
                self.left,
                self.right,
                ablation=self.ablation,
            )
            norm = d48.distance(h[b, pos + 1].float(), target, (), self.left["channel"])
            stats["final_norm_distance"] = norm.detach()
            return self.finish(
                teacher, mask, geom, norm, stats, {"head": samples["head"]}
            )
        with torch.no_grad():
            ts, aux, last, _ = capture(teacher, rows, device, extras=True)
            ta = aux
            if not self.d48_mode:
                targets = targets_for(ts, self.right, aux)
            scores = torch.cat(
                [
                    teacher.lm_head(x).gather(1, c).float()
                    for x, c in zip(
                        last[b, pos].split(128), support.split(128), strict=True
                    )
                ]
            )
            del aux, last
            if not self.d48_mode:
                del ts, ta
        if self.d48_mode:
            import d48

            states, aux, h, _ = capture(self.student, rows, device, extras=True)
            geom, stats = d48.geometry(
                self.d48_mode, states, aux, ts, ta, self.left, self.right
            )
            geom = geom * self.d48_weight
        else:
            states, aux, h, _ = capture(self.student, rows, device, components=True)
            geom, stats = components(
                self.student,
                states,
                aux,
                [dict(z=targets)],
                self.left,
                self.opts,
                device,
            )
        kl, _ = top16_loss(
            self.student.lm_head,
            h[b, pos],
            ids[b, pos + 1],
            [dict(top16=support.tolist(), t_top16=scores.tolist())],
        )
        stats["top16_kl"] = kl.detach()
        return self.finish(teacher, mask, geom, kl, stats, samples)

    def finish(self, teacher, mask, geom, aux_loss, stats, samples):
        count = mask.sum().float()
        world = 1
        if dist.is_initialized():
            dist.all_reduce(count)
            world = dist.get_world_size()
        total = (geom + aux_loss) * (world / count)
        stats = {
            k: v.detach() * (world / count)
            for k, v in dict(stats, link_loss=geom).items()
        }
        stats["response_tokens"] = count
        for name, indices in samples.items():
            n = self.opts.relation_anchors
            target = relation(table(teacher, name), indices, n)
            err = relation_loss(table(self.student, name), indices, n, target)
            total = total + getattr(self.opts, name + "_weight") * err
            stats[name + "_mse"] = err.detach()
        return total, stats
