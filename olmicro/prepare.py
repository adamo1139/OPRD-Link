"""Pin both model snapshots (including Python code) and WikiText-2 raw splits."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PAIR = json.loads((HERE / "pair.json").read_text())
HASHES = json.loads((HERE / "checksums.json").read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare(root):
    import pyarrow.parquet as pq
    import numpy as np
    from tokenizers import Tokenizer

    for name, sha in HASHES.items():
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and digest(dest) == sha:
            continue
        if "/" in name:
            role, file = name.split("/")
            url = f"https://huggingface.co/{PAIR['model']}/resolve/{PAIR[role]['revision']}/{file}"
        else:
            split = "train" if "train" in name else "test"
            url = f"https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/{split}-00000-of-00001.parquet"
        tmp = dest.with_suffix(dest.suffix + ".part")
        print("Downloading", name, flush=True)
        subprocess.run(
            ["curl", "-fLsS", "--retry", "4", url, "-o", str(tmp)], check=True
        )
        if digest(tmp) != sha:
            raise ValueError(f"SHA256 mismatch: {tmp}")
        tmp.replace(dest)
    tok = Tokenizer.from_file(str(root / "student/tokenizer.json"))
    for split, name in [("train", "wiki_train.parquet"), ("test", "wiki.parquet")]:
        text = "".join(pq.read_table(root / name)["text"].to_pylist())
        ids = np.asarray(tok.encode(text, add_special_tokens=False).ids, dtype=np.int32)
        print(split, len(ids), "tokens")
        np.save(root / f"{split}.npy", ids)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
