"""Stream a fixed, source-stratified Dolma 3 sample for D38."""

import io
import json
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen

import numpy as np
from prepare import HASHES, digest

DATASET = "allenai/dolma3_mix-150B-1025"
REV = "afa92bfb22366821c5e6cd427cdd036b34b713ef"
SHARDS = json.loads(Path(__file__).with_name("dolma_shards.json").read_text())
# Relative token counts from Ai2's 150B card, expressed in millions.
WEIGHTS = dict(
    common_crawl=121000,
    olmocr_science_pdfs=19900,
    stack_edu=11100,
    rpj=1290,
    finemath=4100,
    dolma1_7=64.6,
)
NAME = "d38-dolma3-200k-ctx2048"
COUNT = 200000
LENGTH = 2048


def quotas():
    shares = {k: COUNT * w / sum(WEIGHTS.values()) for k, w in WEIGHTS.items()}
    result = {k: int(v) for k, v in shares.items()}
    for k in sorted(shares, key=lambda k: shares[k] - result[k], reverse=True)[
        : COUNT - sum(result.values())
    ]:
        result[k] += 1
    return result


def read_shard(path, n, tok, eos):
    import zstandard

    url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REV}/{path}"
    tokens = np.empty(n * LENGTH + 1, dtype=np.int32)
    pos = 0
    with (
        urlopen(url, timeout=90) as response,
        zstandard.ZstdDecompressor().stream_reader(
            response, read_across_frames=True
        ) as stream,
        io.BufferedReader(stream) as lines,
    ):
        for line in lines:
            text = json.loads(line)["text"]
            if not text or not text.strip():
                continue
            ids = tok.encode(text, add_special_tokens=False).ids
            ids.append(eos)
            size = min(len(ids), len(tokens) - pos)
            tokens[pos : pos + size] = ids[:size]
            pos += size
            if pos == len(tokens):
                break
    if pos <= LENGTH:
        return np.empty((0, LENGTH + 1), dtype=np.int32)
    return np.lib.stride_tricks.sliding_window_view(tokens[:pos], LENGTH + 1)[::LENGTH]


def load(root, tokenizer_sha=None):
    path = root / f"{NAME}.npy"
    info = json.loads((root / f"{NAME}.json").read_text())
    if (
        (tokenizer_sha is not None and info.get("tokenizer_sha256") != tokenizer_sha)
        or info["dataset"] != DATASET
        or info["revision"] != REV
        or info["shards"] != SHARDS
        or info["windows"] != quotas()
        or digest(path) != info["sha256"]
    ):
        raise ValueError("Invalid D38 Dolma cache")
    data = np.load(path, mmap_mode="c")
    if (
        data.shape != (COUNT, LENGTH + 1)
        or data.dtype != np.int32
        or data.min() < 0
        or data.max() >= (50280 if tokenizer_sha else 100352)
    ):
        raise ValueError("Invalid Dolma windows")
    return data, info


def prepare(root, tokenizer_sha=None, config_sha=None):
    from tokenizers import Tokenizer

    path = root / f"{NAME}.npy"
    manifest = root / f"{NAME}.json"
    if path.exists() and manifest.exists():
        print("Verified cached Dolma 3", load(root, tokenizer_sha)[1]["sha256"])
        return
    if digest(root / "student/tokenizer.json") != (
        tokenizer_sha or HASHES["student/tokenizer.json"]
    ) or digest(root / "student/config.json") != (
        config_sha or HASHES["student/config.json"]
    ):
        raise ValueError("Unexpected tokenizer or config")
    tok = Tokenizer.from_file(str(root / "student/tokenizer.json"))
    eos = json.loads((root / "student/config.json").read_text())["eos_token_id"]
    tmp = path.with_suffix(".tmp.npy")
    data = np.lib.format.open_memmap(
        tmp, mode="w+", shape=(COUNT, LENGTH + 1), dtype=np.int32
    )
    used = {}
    pos = 0

    def fetch(job):
        shard, n = job
        for attempt in range(4):
            try:
                result = read_shard(shard, n, tok, eos)
                print(shard, len(result), flush=True)
                return result
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for source, count in quotas().items():
            paths = SHARDS[source]
            # Reserve the last quarter as replacements for short files.
            main = max(1, len(paths) * 3 // 4)
            q, r = divmod(count, main)
            jobs = [
                (p, q + int(i < r)) for i, p in enumerate(paths[:main]) if q or i < r
            ]
            end = pos + count
            for (shard, _), rows in zip(jobs, pool.map(fetch, jobs), strict=True):
                data[pos : pos + len(rows)] = rows
                pos += len(rows)
                used[shard] = len(rows)
            for shard in paths[main:]:
                if pos == end:
                    break
                rows = fetch((shard, end - pos))
                data[pos : pos + len(rows)] = rows
                pos += len(rows)
                used[shard] = len(rows)
            if pos != end:
                raise ValueError(f"Incomplete mix for {source}: short by {end - pos}")
    data.flush()
    del data
    tmp.replace(path)
    info = dict(
        tokenizer_sha256=tokenizer_sha or HASHES["student/tokenizer.json"],
        dataset=DATASET,
        revision=REV,
        shards=SHARDS,
        used_windows=used,
        length=LENGTH,
        windows=quotas(),
        targets=LENGTH * COUNT,
        sha256=digest(path),
    )
    tmp = manifest.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(info, indent=2))
    tmp.replace(manifest)
    print("Dolma 3 ready", quotas(), info["sha256"])


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
