import unittest
from types import SimpleNamespace
from unittest.mock import patch

from train import Rollouts


class SupportTest(unittest.TestCase):
    @patch("train.render_prompt_ids", return_value=[2, 3])
    @patch("train.post")
    def test_support(self, post, render):
        ro = Rollouts.__new__(Rollouts)
        ro.args = SimpleNamespace(temperature=1, max_new_tokens=2, samples=1, sglang="local", max_seq_len=8)
        ro.im_end = 0
        ro.tok = None
        meta = {"output_token_logprobs": [(-4, 17, None)],
                "output_top_logprobs": [[(-i, i, None) for i in range(16)]]}
        post.return_value = [{"meta_info": meta}]
        seq = ro.generate([{"messages": []}], top16=True)[0]
        self.assertEqual(post.call_args.args[1]["top_logprobs_num"], 16)
        self.assertEqual(seq["top16"], [list(range(16))])
        self.assertEqual(seq["ids"], [2, 3, 17])
        meta["output_top_logprobs"][0].pop()
        with self.assertRaises(ValueError):
            ro.generate([{"messages": []}], top16=True)
