"""Publish the measured Run15 -> Link-50 -> PowerOPD-90 checkpoint from rigga."""

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

from geometry import file_hash
from publish_checkpoint import FILES, summary, verify

ROOT = Path("/media/nvme_2tb/maked/poziomka_link/runs")
RUN = ROOT / "link50-poweropd-a10-pp6-20261224-224427"
LINK = ROOT / "link-256d-50steps-20261224-190203" / "step_00050"
REPO = "RockTheBoat/poziomka-instruct-OPRD-Link50-PowerOPD-a10-90"
LINK_REPO = "RockTheBoat/poziomka-instruct-OPRD-Link-256d-50"
WEIGHTS = "model.safetensors"


def recovery_card(run):
    card = summary(run)
    return (
        card.replace(
            "· poweropd · step 90", "· OPRD-Link 256D (50) → PowerOPD α=10 (90)"
        )
        .replace("during training with", "during the 90 recovery steps with")
        .replace(
            "Conversational quality remains unverified pending [Łodyga](https://github.com/adamo1139/lodyga) evaluation.",
            "",
        )
        .replace(
            "## Training diagnostics",
            """## Training history

Run15 first underwent 50 steps of hidden-state and residual-change alignment
with a frozen 256D Link adapter. That stage used 12,800 responses and kept
the LM head and final normalization frozen. This release continues from
Link-50 with a fresh AdamW optimizer. Only sampled-token PowerOPD was active
during recovery. The diagnostics below describe the second stage.

## Polish conversation evaluation

Mean [Łodyga (MT-Bench PL)](https://github.com/adamo1139/lodyga) scores over three runs.

| Checkpoint | Overall | Turn 1 | Turn 2 | Polish |
|---|---:|---:|---:|---:|
| Run15 | 2.25 | 2.46 | 2.03 | 94% |
| Link-50 | 1.07 | 1.31 | 0.84 | 98% |
| This release | 2.12 | 2.55 | 1.69 | 97% |

Individual scores were 1.89, 2.18 and 2.28. Recovery regained much of the
lost quality. The mean remained below Run15, particularly on follow-up
turns, mathematics (1.16 vs 1.72) and code (0.52 vs 0.95). Three runs
give limited precision.

## Training diagnostics""",
        )
    )


def verify_remote(info, folder, digest, card):
    files = {f.rfilename: f for f in info.siblings}
    expected = {*FILES, "README.md"}
    if info.private or set(files) - {".gitattributes"} != expected:
        raise ValueError("Unexpected repository contents or visibility")
    for name in expected:
        entry = files[name]
        if name == WEIGHTS:
            if not entry.lfs or entry.lfs.sha256 != digest:
                raise ValueError("Remote checkpoint SHA-256 mismatch")
            continue
        data = card.encode() if name == "README.md" else (folder / name).read_bytes()
        if entry.lfs:
            matches = entry.lfs.sha256 == hashlib.sha256(data).hexdigest()
        else:
            matches = (
                entry.blob_id
                == hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            )
        if not matches:
            raise ValueError(f"Remote file mismatch: {name}")


def remove_weights(folder, digest):
    path = folder / WEIGHTS
    if not path.exists():
        return
    if (
        path.resolve() != path
        or not (folder / "checkpoint_complete").is_file()
        or file_hash(path) != digest
    ):
        print("Skipped unverified copy", path)
        return
    (folder / "checkpoint_complete").unlink()
    path.unlink()
    latest = folder.parent / "latest"
    if (
        folder.parent.name == "rolling"
        and latest.is_symlink()
        and latest.resolve() == folder
    ):
        latest.unlink()
    print("Removed", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--cleanup", action="store_true")
    parser.add_argument(
        "--include-link",
        action="store_true",
        help="Also publish Link-50 and include it in cleanup",
    )
    args = parser.parse_args()
    if args.cleanup and not args.publish:
        parser.error("--cleanup requires --publish")
    settings = json.loads((RUN / "args.json").read_text())
    if (
        settings["objective"],
        settings["steps"],
        settings["power_alpha"],
        Path(settings["student"]).resolve(),
    ) != ("poweropd", 90, 10, LINK):
        raise ValueError("Unexpected recovery run")
    folder = RUN / "step_00090"
    original = json.loads((LINK.parent / "args.json").read_text())
    base = Path(original["student"])
    digest = publish(
        folder,
        LINK if (LINK / WEIGHTS).exists() else base,
        REPO,
        recovery_card(RUN),
        args.publish,
    )
    if args.include_link:
        if original["steps"] != 50 or original.get("objective", "link") != "link":
            raise ValueError("Unexpected Link run")
        card = (
            summary(LINK.parent)
            .replace(
                "Conversational quality remains unverified pending [Łodyga](https://github.com/adamo1139/lodyga) evaluation.",
                "",
            )
            .replace(
                "## Training diagnostics",
                f"""## Experimental checkpoint before recovery

This is the intermediate representation-only checkpoint. On [Łodyga (MT-Bench PL)](https://github.com/adamo1139/lodyga),
the mean dropped from 2.25 for Run15 to **1.07** (0.96, 1.10, 1.16).
Turn 1 averaged 1.31 and turn 2 averaged 0.84. Responses were often fluent
but generic and missed instructions. Mathematics scored 0.28 and coding 0.15.
Use this checkpoint for studying representation transfer. The subsequent
[90-step PowerOPD recovery](https://huggingface.co/{REPO}) scored 2.12.

## Training diagnostics""",
            )
        )
        link_digest = publish(LINK, base, LINK_REPO, card, args.publish)
    if args.cleanup:
        remove_weights(RUN / "rolling" / folder.name, digest)
        remove_weights(folder, digest)
        if args.include_link:
            remove_weights(LINK.parent / "rolling" / LINK.name, link_digest)
            remove_weights(LINK, link_digest)
        elif (LINK / WEIGHTS).exists():
            remove_weights(
                LINK.parent / "rolling" / LINK.name, file_hash(LINK / WEIGHTS)
            )


def publish(folder, reference, repo, card, enabled, *, receipt=None):
    receipt = receipt or folder.parent / "hf_verified.json"
    local = (folder / WEIGHTS).is_file()
    print(card, flush=True)
    if local:
        verify(folder, reference)
        digest = file_hash(folder / WEIGHTS)
    else:
        digest = json.loads(receipt.read_text())["sha256"]
    if not enabled:
        return digest
    api = HfApi()
    if not local:
        saved = json.loads(receipt.read_text())
        revision = saved["url"].split("/")[-1]
        if saved["url"] != f"https://huggingface.co/{repo}/tree/{revision}":
            raise ValueError("Wrong upload receipt")
        verify_remote(
            api.model_info(repo, revision=revision, files_metadata=True),
            folder,
            digest,
            card,
        )
        print("Reverified", saved["url"])
        return digest
    api.create_repo(repo, private=False, exist_ok=True)
    info = api.model_info(repo)
    if info.private:
        raise ValueError("Expected a public repository")
    if any(f.rfilename != ".gitattributes" for f in info.siblings or []):
        revision = (
            info.sha
        )  # Recheck an interrupted upload without overwriting anything.
    else:
        ops = [
            CommitOperationAdd(path_in_repo=n, path_or_fileobj=str(folder / n))
            for n in FILES
        ]
        ops.append(
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card.encode())
        )
        revision = api.create_commit(
            repo_id=repo,
            operations=ops,
            parent_commit=info.sha,
            commit_message=f"Publish {repo}",
        ).oid
    remote = api.model_info(repo, revision=revision, files_metadata=True)
    verify_remote(remote, folder, digest, card)
    url = f"https://huggingface.co/{repo}/tree/{revision}"
    receipt.write_text(json.dumps(dict(url=url, sha256=digest), indent=2))
    print("Verified", url, flush=True)
    return digest


if __name__ == "__main__":
    main()
