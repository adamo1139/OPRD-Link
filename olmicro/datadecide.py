"""D49 pinned DataDecide Dolma 1.7 MHA pair and isolated data cache."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import torch
from prepare import digest, HASHES
from train import load_transformers

DIRECTORY = "student"
TOK = "30d71356c5ba154006df5bbb4a0583fc434525ceeb2f27a7d8a237ce5db26dc6"
SIZE = os.environ.get("DD_SIZE", "300m")
SMALL = SIZE != "530m"
CONFIG = (
    "a0104f691ec7a7f6ccd3fb94aa55f4da01e5f5d74e38776825d1dcb3a81c67cd"
    if SMALL
    else "168cc2df0af1439707d9316a3d8ebe09282583a3e94071ed35a016979e295651"
)
STEP = (320 if SMALL else 448) * 2048


def point(step, revision, sha):
    return dict(
        branch=f"step{step}-seed-default",
        revision=revision,
        tokens=step * STEP,
        sha256=sha,
    )


LATE_PAIR = (
    dict(
        model="allenai/DataDecide-dolma1_7-300M",
        tokens_per_step=STEP,
        student=point(
            42500,
            "4f38541ca875919029e568702242c21b1916443a",
            "47ba5e9bd18dceb4d1fb7ad8af518e4f5d7c7d3cc3d2ffb7882db2972812cd38",
        ),
        teacher=point(
            45787,
            "4b1b42ff7c5224a077c4f5624824dd7c8bbe98d7",
            "b2d4cbab66bdccaaa346a844e26b5fbfd1f369221453f38a34559d1fb3ca5138",
        ),
    )
    if SMALL
    else dict(
        model="allenai/DataDecide-dolma1_7-530M",
        tokens_per_step=STEP,
        student=point(
            48750,
            "f6c4ebba179d09e8aaf4ccf48151886407c467d2",
            "76d697999400969b976dbe7f66e310703fa21fad4a47b20973e81839e42531c8",
        ),
        teacher=point(
            55000,
            "e2c28d68d226204819bb80a514836a04e4b62ad1",
            "43b726b63b49ffb77d40cbe1f48334a7317e35b63399f461588c977c94817a55",
        ),
    )
)


D51 = {
    "300m-38750": point(
        38750,
        "ea16d9c2f7234d7a342b64c1d62b5910574254a6",
        "9d7fb682fa6141ab971a2dff41f247bd80a9533c29eea37fd020d7472445a8b6",
    ),
    "300m-31250": point(
        31250,
        "e8b07659747686d1cc234e7434b0c9b81b811256",
        "687edbce7abbfa1349c182cfe04722347cfdd0b7ec4caa6c217c8e4735e0c063",
    ),
}
BASE_PAIR = LATE_PAIR
if SIZE in D51:
    LATE_PAIR = dict(BASE_PAIR, student=D51[SIZE])
elif SIZE not in ("300m", "530m"):
    raise ValueError(f"Unknown DataDecide size {SIZE}")


def fetch(url, path, sha):
    if path.exists() and digest(path) == sha:
        return
    tmp = path.with_suffix(".part")
    subprocess.run(["curl", "-fLsS", "--retry", "4", url, "-o", str(tmp)], check=True)
    if digest(tmp) != sha:
        raise ValueError(f"Checksum failed for {path}")
    tmp.replace(path)


def remap(state, depth):
    """Same pre-RMSNorm decoder in native HF Llama layout. No learned changes."""
    source = {
        k.removeprefix("model.transformer.").removesuffix(".weight"): v
        for k, v in state.items()
    }
    dst = {
        "model.embed_tokens.weight": source.pop("wte"),
        "model.norm.weight": source.pop("ln_f"),
        "lm_head.weight": source.pop("ff_out"),
    }
    for i in range(depth):
        pre = f"model.layers.{i}."

        def take(k):
            return source.pop(f"blocks.{i}.{k}")

        for key, x in zip("qkv", take("att_proj").chunk(3), strict=True):
            dst[pre + f"self_attn.{key}_proj.weight"] = x
        up, gate = take("ff_proj").chunk(2)
        dst[pre + "mlp.up_proj.weight"] = up
        dst[pre + "mlp.gate_proj.weight"] = gate
        for k, name in [
            ("attn_norm", "input_layernorm"),
            ("ff_norm", "post_attention_layernorm"),
            ("attn_out", "self_attn.o_proj"),
            ("ff_out", "mlp.down_proj"),
        ]:
            dst[pre + name + ".weight"] = take(k)
    if source:
        raise ValueError(list(source))
    return dst


def convert(src, dest, c):
    from safetensors.torch import load_file, save_file

    factory = load_transformers()
    from transformers import LlamaConfig

    cfg = LlamaConfig(
        vocab_size=c["embedding_size"],
        hidden_size=c["d_model"],
        intermediate_size=c["d_model"] * c["mlp_ratio"] // 2,
        num_hidden_layers=c["n_layers"],
        num_attention_heads=c["n_heads"],
        num_key_value_heads=c["n_heads"],
        max_position_embeddings=c["max_sequence_length"],
        rms_norm_eps=c["layer_norm_eps"],
        rope_parameters=dict(rope_type="default", rope_theta=float(c["rope_theta"])),
        tie_word_embeddings=False,
        pad_token_id=c["pad_token_id"],
        bos_token_id=None,
        eos_token_id=c["eos_token_id"],
        dtype=torch.bfloat16,
    )
    cfg.architectures = ["LlamaForCausalLM"]
    with torch.device("meta"):
        model = factory.from_config(cfg)
    weights = remap(load_file(str(src)), cfg.num_hidden_layers)
    model.load_state_dict(weights, strict=True, assign=True)
    cfg.save_pretrained(dest)
    tmp = dest / "model.tmp"
    save_file(
        {k: v.bfloat16().contiguous() for k, v in weights.items()},
        str(tmp),
        metadata={"format": "pt"},
    )
    tmp.replace(dest / "model.safetensors")


def verified(root):
    info = json.loads((root / "pair.json").read_text())
    if info["pair"] != LATE_PAIR or any(
        info["hashes"][role + "/tokenizer.json"] != TOK
        for role in ("student", "teacher")
    ):
        raise ValueError("Wrong DataDecide pair")
    return info["hashes"]


def prepare(root):
    import dolma
    import pyarrow.parquet as pq
    import numpy as np
    from tokenizers import Tokenizer

    root.mkdir(exist_ok=True, parents=True)
    (root / "runs").mkdir(exist_ok=True)
    hashes = {}
    if SIZE in D51:
        base = root.parent / "datadecide-300m"
        info = json.loads((base / "pair.json").read_text())
        if info["pair"] != BASE_PAIR or root.name != "datadecide-" + SIZE:
            raise ValueError(
                "Expected the original D49 teacher and an isolated D51 root"
            )
        for name in ("teacher", "test.npy", dolma.NAME + ".npy", dolma.NAME + ".json"):
            path = root / name
            if not path.exists():
                path.symlink_to((base / name).resolve(strict=True))
            if not path.samefile(base / name):
                raise ValueError(f"Wrong shared D49 input: {path}")
        for name, sha in info["hashes"].items():
            if name.startswith("teacher/") or name == "test.npy":
                if digest(root / name) != sha:
                    raise ValueError(f"Changed D49 input: {name}")
                hashes[name] = sha
    for role in ("student",) if SIZE in D51 else ("student", "teacher"):
        folder = root / role
        folder.mkdir(exist_ok=True)
        spec = LATE_PAIR[role]
        print(role, spec, flush=True)
        base = (
            f"https://huggingface.co/{LATE_PAIR['model']}/resolve/{spec['revision']}/"
        )
        fetch(base + "tokenizer.json", folder / "tokenizer.json", TOK)
        fetch(base + "config.json", folder / "original.json", CONFIG)
        receipt = folder / "conversion.json"
        if not receipt.exists():
            src = folder / "original.safetensors"
            fetch(base + "model.safetensors", src, spec["sha256"])
            convert(src, folder, json.loads((folder / "original.json").read_text()))
            receipt.write_text(
                json.dumps(
                    dict(
                        source=spec,
                        weights=digest(folder / "model.safetensors"),
                        config=digest(folder / "config.json"),
                    )
                )
            )
            src.unlink()
        rec = json.loads(receipt.read_text())
        if (
            rec["source"] != spec
            or rec["weights"] != digest(folder / "model.safetensors")
            or rec["config"] != digest(folder / "config.json")
        ):
            raise ValueError(f"Invalid conversion in {folder}")
        for name in ("config.json", "model.safetensors", "tokenizer.json"):
            hashes[role + "/" + name] = digest(folder / name)
    if SIZE in D51:
        dolma.load(root, TOK)
        (root / "pair.json").write_text(
            json.dumps(dict(pair=LATE_PAIR, hashes=hashes), indent=2)
        )
        print("D51 ready", root, LATE_PAIR, flush=True)
        return
    wiki = root / "wiki.parquet"
    if (
        not wiki.exists()
        and (root.parent / wiki.name).exists()
        and digest(root.parent / wiki.name) == HASHES[wiki.name]
    ):
        shutil.copyfile(root.parent / wiki.name, wiki)
    fetch(
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet",
        wiki,
        HASHES[wiki.name],
    )
    tok = Tokenizer.from_file(str(root / "student/tokenizer.json"))
    ids = tok.encode(
        "".join(pq.read_table(wiki)["text"].to_pylist()), add_special_tokens=False
    ).ids
    np.save(root / "test.npy", np.asarray(ids, dtype=np.int32))
    hashes["test.npy"] = digest(root / "test.npy")
    dolma.prepare(root, tokenizer_sha=TOK, config_sha=hashes["student/config.json"])
    (root / "pair.json").write_text(
        json.dumps(dict(pair=LATE_PAIR, hashes=hashes), indent=2)
    )
    print("D49 ready", root, shutil.disk_usage(root).free / 2**30, "GiB free")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
