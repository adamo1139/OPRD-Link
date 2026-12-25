import tempfile
import threading
import unittest
from pathlib import Path
import torch
from calibration import calibrate
from geometry import load_link
from probe_components import CHANNELS
from test_link import fixture
from teacher_server import request, score, server
from features import capture
from link_v2 import components, fetch, relation, relation_loss, table, endpoint
from pipeline import masters


def setup(root, s=None, t=None):
    s, t, _, _, rows, args, _ = fixture(root, s, t)
    data, _ = calibrate(s, t, rows[:14], rows[14:], {}, args, signals=CHANNELS)
    path = Path(root) / "components.pt"
    torch.save(data, path)
    sl, tl = [
        load_link(path, r, "cpu", components=True) for r in ("student", "teacher")
    ]
    sl["vocab"] = list(range(64))
    args.hidden_weight, args.attention_weight, args.ffn_weight = 8.0, 6.0, 25.0
    args.embedding_weight = args.head_weight = 50.0
    args.relation_active = 16
    args.relation_anchors = 8
    args.seed = args.current_step = 1
    s.offset = 0
    mb = [
        dict(r, top16=[list(range(16))] * (len(r["ids"]) - r["start"]))
        for r in rows[:2]
    ]
    return s, t, sl, tl, mb, args


def check(root, s=None, t=None):
    s, t, sl, tl, mb, args = setup(root, s, t)
    score(t, tl, mb, "cpu", 32, True)
    assert mb[0]["z"].size(0) == 3
    s.requires_grad_(True).train()
    s.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    args.hidden_weight = args.attention_weight = 0.0
    h, aux, _, _ = capture(s, mb, "cpu", components=True)
    loss, _ = components(s, h, aux, mb, sl, args, "cpu")
    loss.backward()
    for block in s.model.layers:
        attn = block.attention if hasattr(block, "attention") else block.self_attn
        assert all(p.grad is None or not p.grad.any() for p in attn.parameters())
        assert any(p.grad is not None and p.grad.any() for p in block.mlp.parameters())
    s.zero_grad(set_to_none=True)
    args.hidden_weight, args.attention_weight = 8.0, 6.0
    h, aux, _, _ = capture(s, mb, "cpu", components=True)
    loss, stats = components(s, h, aux, mb, sl, args, "cpu")
    loss.backward()
    assert s.get_input_embeddings().weight.grad.norm() > 0
    torch.testing.assert_close(
        loss, sum(v for k, v in stats.items() if k.endswith("_weighted"))
    )


class V2(unittest.TestCase):
    def test_local(self):
        with tempfile.TemporaryDirectory() as root:
            check(root)

    def test_wire(self):
        with tempfile.TemporaryDirectory() as root:
            s, t, sl, tl, mb, args = setup(root)
            with self.assertRaises(ValueError):
                load_link(Path(root) / "components.pt", "student", "cpu")
            with server(0, t, tl, "cpu", 32) as http:
                thread = threading.Thread(target=http.serve_forever)
                thread.start()
                try:
                    args.teacher = f"http://127.0.0.1:{http.server_port}"
                    request(args.teacher, mb, sl["digest"])
                    assert mb[0]["z"].shape[:2] == (3, 3)
                    pairs = masters(s)
                    for name in ("embedding", "head"):
                        s.offset = 0 if name == "embedding" else 1
                        s.is_last = bool(s.offset)
                        ids = list(range(24))
                        target = fetch(args.teacher, sl["digest"], name, ids, 8, "cpu")
                        torch.testing.assert_close(
                            target, relation(table(t, name), ids, 8)
                        )
                        assert relation_loss(table(t, name), ids, 8, target) == 0
                        result = endpoint(s, mb, sl, args, "cpu")
                        assert result[name + "_weighted"] > 0
                        assert (
                            next(m for p, m in pairs if p is table(s, name)).grad.norm()
                            > 0
                        )
                finally:
                    http.shutdown()
                    thread.join()
