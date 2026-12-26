import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch
import link_v3
from probe_whiten import prepare, graphs
from probe_v03 import reference
from features import capture
from pipeline import partition
from teacher_server import request, server
from test_link import tiny


class WhiteTest(unittest.TestCase):
    def test_wire_and_gradients(self):
        torch.manual_seed(8)
        s, t = tiny(16, 2), tiny(24, 3).requires_grad_(False)
        rows = [
            dict(ids=torch.randint(1, 63, (7 + i,)).tolist(), start=3) for i in range(6)
        ]
        opt = SimpleNamespace(shrink=8.0, objective="link-v3")
        spec = dict(keys=[1, 2], indices=[[0, 1, 2]])
        edges = dict(raw=[0, 1, 3], conditional=[0, 1, 3], pool0=[0, 2, 3])
        data = dict(
            version=link_v3.VERSION,
            keys=spec["keys"],
            edges=edges["conditional"],
            anchors=3,
        )
        refs = []
        transforms = []
        for m, role, plan in [
            (s, "student", dict(conditional=[0, 1, 2], pool0=[0, 1, 2])),
            (t, "teacher", edges),
        ]:
            data[role] = link_v3.calibrate(
                m, rows[:2], rows[2:3], spec, opt, plan["conditional"], "cpu", 0.1
            )
            ref = reference(m, rows[:2], rows[2:3], spec["keys"], spec["indices"], opt)
            refs.append(ref)
            transforms.append(
                prepare(m, ref, rows[:2], rows[2:3], spec["indices"], plan, "cpu", 0.1)
            )
        mb = rows[3:]
        expected = sum(
            next(
                graphs([s, t], refs, None, r, edges, transforms, ["white_conditional"])
            )["white_conditional"]
            for r in mb
        )
        params = [s.model.embed_tokens.weight, *s.model.layers.parameters()]
        grads = torch.autograd.grad(expected, params)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "test.pt"
            torch.save(data, path)
            sl = link_v3.load(path, "student", "cpu")
            tl = link_v3.load(path, "teacher", "cpu")
            with server(0, t, tl, "cpu", 32) as http:
                thread = threading.Thread(target=http.serve_forever)
                thread.start()
                try:
                    url = f"http://127.0.0.1:{http.server_port}"
                    request(url, mb, sl["digest"])
                    request(url, [dict(rows[0])], sl["digest"], False)
                finally:
                    http.shutdown()
                    thread.join()
            self.assertEqual(mb[0]["z"].dtype, torch.float32)
            partition(s, 0, opt, cuts=(0, 2))
            loss = link_v3.local_loss(capture(s, mb, "cpu")[0], mb, sl, 0)
            torch.testing.assert_close(loss, expected)
            for x, y in zip(torch.autograd.grad(loss, params), grads):
                torch.testing.assert_close(x, y, atol=2e-6, rtol=2e-4)
            self.assertGreater(grads[0].norm(), 0)
