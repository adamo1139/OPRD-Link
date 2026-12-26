"""Loopback HTTP. Binary BF16 or FP32 targets per local batch, KL-only evaluation."""

import argparse
import json
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
import torch
import link_v3
import torch.nn.functional as F
from common import load_model
from features import microbatches, capture, targets_for
from geometry import load_link


def request(url, seqs, digest, targets=True):
    rows = [dict(ids=s["ids"], start=s["start"]) for s in seqs]
    for row, seq in zip(rows, seqs):
        if "top16" in seq:
            row["top16"] = seq["top16"]
    data = json.dumps(dict(seqs=rows, digest=digest, targets=targets)).encode()
    with urllib.request.urlopen(url + "/score", data=data, timeout=3600) as response:
        meta = json.loads(response.readline())
        if len(meta["logp"]) != len(rows):
            raise ValueError("Teacher batch size mismatch")
        for i, (s, lp) in enumerate(zip(seqs, meta["logp"])):
            n = len(s["ids"]) - s["start"]
            if len(lp) != n:
                raise ValueError("Response length mismatch")
            s["t_logp"] = lp
            if "top16" in s:
                scores = meta["top16"][i]
                if len(scores) != n or any(len(row) != 16 for row in scores):
                    raise ValueError("Teacher top-16 length mismatch")
                s["t_top16"] = scores
            if targets:
                layers, d = meta["shape"]
                channels = meta.get("channels", 2)
                dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[meta.get("dtype", "bf16")]
                buf = bytearray(channels * layers * n * d * dtype.itemsize)
                if response.readinto(buf) != len(buf):
                    raise IOError("Truncated teacher payload")
                s["z"] = torch.frombuffer(buf, dtype=dtype).reshape(channels, layers, n, d)
        if response.read(1):
            raise ValueError("Excess teacher payload")
    return seqs


@torch.no_grad()
def score(model, link, rows, device, budget, targets):
    head = model.get_output_embeddings()
    top16 = any("top16" in s for s in rows)
    if top16:
        for s in rows:
            if len(s["top16"]) != len(s["ids"]) - s["start"] or any(
                len(r) != 16 or min(r) < 0 or max(r) >= head.weight.size(0) for r in s["top16"]
            ):
                raise ValueError("Invalid student support")
    white = link.get("version") == link_v3.VERSION
    for batch in microbatches(rows, budget, 32):
        states, aux, last, ids = capture(model, batch, device, extras=targets and "signals" in link, retain_states=targets)
        if targets:
            if white:
                z = link_v3.project(states, batch, link).unsqueeze(0).cpu()
            else:
                z = targets_for(states, link, aux).cpu()
            states.clear()
        # One host transfer for all sampled log probabilities in this microbatch.
        hidden, labels = [], []
        for b, s in enumerate(batch):
            start, end = s["start"], len(s["ids"])
            hidden.append(last[b, start - 1 : end - 1])
            labels.append(ids[b, start:end])
        h, y = torch.cat(hidden), torch.cat(labels)
        if top16:
            ids16 = torch.tensor([r for s in batch for r in s["top16"]], device=device)
        sampled, selected = [], []
        for i, (x, target) in enumerate(zip(h.split(512), y.split(512))):
            logits = head(x).float()
            sampled.append(-F.cross_entropy(logits, target, reduction="none"))
            if top16:
                selected.append(logits.gather(1, ids16[i*512:(i+1)*512]))
            del logits
        lp = torch.cat(sampled).cpu()
        if top16:
            scores = torch.cat(selected).cpu()
        offset = 0
        for s in batch:
            stop = offset + len(s["ids"]) - s["start"]
            if targets:
                s["z"] = z[:, :, offset:stop].contiguous()
            if top16:
                s["scores"] = scores[offset:stop].tolist()
            s["logp"] = lp[offset:stop].tolist()
            offset = stop
        del h, hidden
        del last, states, aux


def server(port, model, link, device, budget):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(link["digest"].encode())

        def do_POST(self):
            try:
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/relations" and "signals" in link and payload["digest"] == link["digest"]:
                    from link_v2 import table, relation
                    with torch.no_grad():
                        matrix = relation(table(model, payload["name"]), payload["ids"], payload["n"]).cpu()
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(memoryview(matrix.numpy()).cast("B"))
                    return
                if self.path != "/score" or payload["digest"] != link["digest"]:
                    raise ValueError("Wrong endpoint or adapter")
                rows = payload["seqs"]
                score(model, link, rows, device, budget, payload["targets"])
                shape = list(rows[0]["z"].shape[1::2]) if payload["targets"] else None
                channels = rows[0]["z"].size(0) if payload["targets"] else 0
                header = (
                    json.dumps(
                        dict(logp=[r["logp"] for r in rows], shape=shape, channels=channels,
                             dtype="fp32" if link.get("version") == link_v3.VERSION else "bf16",
                             top16=[r.get("scores") for r in rows]),
                        allow_nan=False,
                    ).encode()
                    + b"\n"
                )
            except Exception as exc:
                self.send_error(400, str(exc))
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(header)
            if payload["targets"]:
                for row in rows:
                    self.wfile.write(memoryview(row["z"].view(torch.uint8).numpy()).cast("B"))

    return HTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher", required=True)
    p.add_argument("--link")
    p.add_argument("--port", type=int, default=30401)
    p.add_argument("--batch-tokens", type=int, default=2048)
    p.add_argument("--components", action="store_true")
    p.add_argument("--white-conditional", action="store_true")
    a = p.parse_args()
    if a.white_conditional:
        link = link_v3.load(a.link, "teacher", "cuda:0", a.teacher)
    else:
        link = load_link(a.link, "teacher", "cuda:0", a.teacher, components=a.components) if a.link else {"digest": "poweropd"}
    model = load_model(a.teacher, "cuda:0")
    server(a.port, model, link, "cuda:0", a.batch_tokens).serve_forever()
