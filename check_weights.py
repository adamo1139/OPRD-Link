"""Check local Hugging Face safetensors paths before starting workers."""

import json
import sys
from pathlib import Path


def check_weights(root):
    single = root / "model.safetensors"
    index = root / "model.safetensors.index.json"
    files = [single]
    if not single.exists() and index.is_file():
        mapping = json.loads(index.read_text()).get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError(f"Invalid weight_map in {index}")
        files = [root / name for name in sorted(set(mapping.values()))]
    for path in files:
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Missing or empty weights: {path}")
    return len(files)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    print(f"Found {check_weights(folder)} weight file(s) in {folder}")
