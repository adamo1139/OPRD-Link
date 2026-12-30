"""Isolated late Olmicro student, sharing the verified architecture and tokenizer."""

import shutil
import subprocess
import sys
from pathlib import Path
from prepare import PAIR, HASHES, digest

DIRECTORY = "student-181000"
LATE_PAIR = dict(
    PAIR,
    student=dict(
        branch="stage1-step0181000",
        revision="3bdbc63121d6b8b5a4cb05f57ee87071f132c8d2",
        tokens=181000 * PAIR["tokens_per_step"],
    ),
)
LATE_HASHES = dict(HASHES)
LATE_HASHES["student/model.safetensors"] = (
    "6e14bac7c82a76b438e12d02386749dc89cb5ee11cf7ed21b541ae0b1ece0669"
)


def prepare(root):
    folder = root / DIRECTORY
    folder.mkdir(exist_ok=True)
    for name, sha in LATE_HASHES.items():
        if not name.startswith("student/"):
            continue
        dest = folder / Path(name).name
        if dest.exists():
            if digest(dest) != sha:
                raise ValueError(f"Unexpected file {dest}")
            continue
        temp = dest.with_suffix(dest.suffix + ".part")
        if dest.name == "model.safetensors":
            url = f"https://huggingface.co/{PAIR['model']}/resolve/{LATE_PAIR['student']['revision']}/{dest.name}"
            subprocess.run(
                ["curl", "-fL", "--retry", "4", url, "-o", str(temp)], check=True
            )
        else:
            shutil.copyfile(root / "teacher" / dest.name, temp)
        if digest(temp) != sha:
            raise ValueError(f"Unexpected digest for {temp}")
        temp.replace(dest)
    print("Verified", folder, LATE_PAIR["student"])


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
