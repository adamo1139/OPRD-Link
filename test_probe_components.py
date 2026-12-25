import copy
import json
from pathlib import Path
import tempfile
import unittest
import torch
from probe_components import CHANNELS, alignment, compare, endpoints
from probe_component_grad import gradients
from calibration import calibrate
from test_link import fixture


def exercise(root, base=None, teacher=None):
    s, t, sl, _, rows, args, _ = fixture(root, base, teacher)
    s.requires_grad_(False)
    t.requires_grad_(False)
    fit = [dict(r, positions=[4, 6, 7]) for r in rows[:14]]
    val = rows[14:]
    data, stats = calibrate(s, t, fit, val, {}, args, signals=CHANNELS)
    assert data["version"] == "component-probe-1"
    for q in CHANNELS:
        plan = data[q]["plan"]
        torch.testing.assert_close(plan.sum(), torch.tensor(1.0))
        if q in ("hidden", "delta"):
            torch.testing.assert_close(plan, sl[q]["plan"])
    result = alignment(s, t, data, stats, val[:1], root)
    assert len(result["overlap"]) == 6
    assert all(r["sum_rms"] == 0 for r in compare(s, s, val[0]))
    assert endpoints([t, s, s], torch.arange(20))["base_link_embedding"]["rmse"] == 0
    changed = copy.deepcopy(s)
    with torch.no_grad():
        changed.get_input_embeddings().weight.mul_(-1)
    replay = compare(s, changed, val[0])
    assert all(r["sum_rms"] == 0 for r in replay if r["mode"] == "fixed")
    assert any(r["sum_rms"] > 0 for r in replay if r["mode"] == "natural")
    before = [p.detach().clone() for p in s.parameters()]
    gradients(
        s,
        t,
        data,
        val[:4],
        [1, 2],
        torch.arange(64),
        torch.arange(20),
        root,
        lambda name, obj: json.dumps(obj, allow_nan=False),
        "cpu",
    )
    for p, w in zip(s.parameters(), before):
        assert not p.requires_grad and p.grad is None and torch.equal(p, w)
    records = [json.loads(line) for line in (root / "C.jsonl").read_text().splitlines()]
    for r in records:
        n = r["combined"]["norm"]
        if r["group"] == "attention":
            assert n[3] > 0 and n[5] > 0 and n[6] == 0
        elif r["group"] != "block":
            assert n[5] == 0 and n[6] > 0
            if r["block"] == 2:
                assert n[2] == 0 and r["combined"]["cos"][2][4] is None
                torch.testing.assert_close(n[3], n[6])
    return records


class ComponentTest(unittest.TestCase):
    def test_components(self):
        with tempfile.TemporaryDirectory() as tmp:
            exercise(Path(tmp))
