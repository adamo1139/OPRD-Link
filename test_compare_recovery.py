import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file
from compare_recovery import compare, metrics, stats, parent


class Recovery(unittest.TestCase):
    def test_projection(self):
        a = torch.tensor([1.0, 2.0])
        b = torch.tensor([2.0, 2.0])
        undone = metrics(stats(a, b, a))
        self.assertEqual(undone["cos_updates"], -1)
        self.assertEqual(undone["retained"], 0)
        self.assertEqual(undone["final_pct"], 0)
        orthogonal = metrics(stats(a, b, b + torch.tensor([0.0, 3.0])))
        self.assertEqual(orthogonal["retained"], 1)
        self.assertEqual(orthogonal["cos_updates"], 0)
        self.assertIsNone(metrics(stats(a, a, b))["retained"])

    def test_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, link, final = [
                Path(tmp) / p for p in ("base", "link/step_00050", "repair/step_00090")
            ]
            for p in (base, link, final):
                p.mkdir(parents=True)
            key = "model.layers.0.mlp.experts.1.up_proj.weight"
            router = "model.layers.0.mlp.gate.weight"
            for p, v in [(base, 1), (link, 3), (final, 2)]:
                weights = {
                    key: torch.tensor([v], dtype=torch.bfloat16),
                    router: torch.ones(3),
                }
                if p == base:
                    for i, k in enumerate(weights):
                        save_file({k: weights[k]}, str(p / f"model-{i}.safetensors"))
                else:
                    save_file(weights, str(p / "model.safetensors"))
            groups, rows = compare(base, link, final)
            self.assertEqual(groups["all"]["final_pct"], 50)
            self.assertEqual(groups["block/01"]["retained"], 0.5)
            self.assertEqual(groups["part/routers"]["changed_pct"], 0)
            self.assertEqual(groups["part/routed_experts"], rows[key])
            with self.assertRaises(ValueError):
                parent(final, "poweropd")
            (final / "checkpoint_complete").touch()
            (final.parent / "args.json").write_text(
                json.dumps(dict(student=str(link), objective="poweropd"))
            )
            self.assertEqual(parent(final, "poweropd"), link)
            (link / "checkpoint_complete").touch()
            (link.parent / "args.json").write_text(
                json.dumps(dict(student=str(base), link="link.pt", link_digest="abc"))
            )
            self.assertEqual(parent(link, "link"), base)
            save_file({key: torch.ones(3)}, str(final / "model.safetensors"))
            with self.assertRaisesRegex(ValueError, "mismatched keys"):
                compare(base, link, final)
