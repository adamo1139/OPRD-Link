"""Extend assistant supervision to user message bodies in v13 chats."""


def add_user_targets(rows, tokenizer):
    start, end = [
        tokenizer.convert_tokens_to_ids(t) for t in ("<|im_start|>", "<|im_end|>")
    ]
    header = tokenizer.encode("<|im_start|>user\n", add_special_tokens=False)
    if start == end or not header or header[0] != start:
        raise ValueError("Expected v13 chat delimiters")
    count = 0
    for row in rows:
        ids = row["ids"]
        extra = []
        for i, token in enumerate(ids):
            if token == start and ids[i : i + len(header)] == header:
                lo = i + len(header)
                hi = ids.index(end, lo)
                if hi == lo or start in ids[lo:hi]:
                    raise ValueError("Malformed user message")
                extra.extend(range(lo, hi + 1))
        if not extra or not set(extra).isdisjoint(row["targets"]):
            raise ValueError(f"Unexpected user mask for {row['id']}")
        row["targets"] = sorted(row["targets"] + extra)
        count += len(extra)
    return count
