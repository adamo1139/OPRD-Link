import tempfile
import unittest
from pathlib import Path

from common import write_jsonl
from prepare_sft import eligible, prepare


def conversation(key, turns, length):
    messages = [dict(role="system", content="system")]
    for _ in range(turns):
        messages.extend(
            [
                dict(role="user", content=str(length)),
                dict(role="assistant", content="ok"),
            ]
        )
    return dict(
        id=key, messages=messages, meta=dict(thinking="off"), jakosc=dict(ocena=50)
    )


class Tokenizer:
    def convert_tokens_to_ids(self, token):
        return 9

    def apply_chat_template(self, messages, **kwargs):
        n = int(messages[1]["content"])
        return dict(
            input_ids=[0] * (n - 4) + [1, 9, 1, 9],
            assistant_masks=[0] * (n - 4) + [0, 1, 0, 1],
        )


class MultiTurnTest(unittest.TestCase):
    def test_pairs(self):
        row = conversation("a", 1, 50)
        self.assertTrue(eligible(row))
        self.assertFalse(eligible(row, 2))
        row = conversation("b", 2, 50)
        self.assertTrue(eligible(row, 2))
        row["messages"].pop()
        self.assertFalse(eligible(row, 2))

    def test_complete_conversations(self):
        with tempfile.TemporaryDirectory() as d:
            src, exclude = Path(d) / "src", Path(d) / "exclude"
            write_jsonl(
                src,
                [
                    conversation("a", 1, 500),
                    conversation("b", 2, 4096),
                    conversation("c", 2, 4097),
                    conversation("d", 2, 2049),
                    conversation("e", 2, 100),
                ],
            )
            write_jsonl(exclude, [dict(id="e:1")])
            args = src, exclude, Tokenizer(), 1, 1
            train, val = prepare(*args, 4096, 221, min_turns=2)
            self.assertEqual({r["id"] for r in train + val}, {"b", "d"})
            for r in train + val:
                self.assertEqual(r["turns"], 2)
                self.assertEqual(r["targets"], [len(r["ids"]) - 3, len(r["ids"]) - 1])
            with self.assertRaisesRegex(ValueError, "Insufficient"):
                prepare(*args, 2048, 221, min_turns=2)
