"""Shared JSONL, tokenizer and model loading helpers."""

import json
import os
from pathlib import Path

# W srodowisku ENTER siedzi TF 2.15 z protobufem 7 - import modelingu przez
# transformers wywala sie na nim (MessageFactory.GetPrototype). TF nie jest nam potrzebny.
os.environ.setdefault("USE_TF", "0")

import torch


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path, rows):
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def wczytaj_dotenv(*paths):
    """Uzupelnia os.environ z plikow .env (prawdziwa zmienna ma pierwszenstwo)."""
    for path in paths:
        path = Path(path)
        if not path.is_file():
            continue
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


def render_prompt_ids(tokenizer, messages, thinking=None):
    """Prompt z generation promptem jako tokeny - tak samo jak chat/chat_poziomka.py.

    thinking=None nie przekazuje enable_thinking (szablony bez tej opcji).
    """
    kwargs = {} if thinking is None else {"enable_thinking": thinking}
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
    return tokenizer.encode(text, add_special_tokens=False)


def check_same_vocab(tok_a, tok_b):
    """This implementation feeds the same token IDs to both models."""
    if tok_a.get_vocab() != tok_b.get_vocab():
        raise ValueError("Tokenizery ucznia i nauczyciela maja rozne slowniki - ten kod zaklada wspolny.")


def load_model(path, device, dtype=torch.bfloat16, attn="sdpa"):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=dtype, attn_implementation=attn, trust_remote_code=True
    )
    model.to(device).eval()
    model.requires_grad_(False)
    return model
