import unittest
import torch
from torch import nn
from test_delta import Net
from delta import DeltaKD
from audit_grad import profile


class TestProfile(unittest.TestCase):
    def test_components(self):
        torch.manual_seed(1)

        def model():
            m = nn.Module()
            m.model = Net()
            m.lm_head = nn.Linear(8, 11)
            return m

        student = model()
        teacher = model().requires_grad_(False)
        ids = torch.randint(11, (1, 19))
        kd = DeltaKD(student, torch.eye(15), True)
        r = profile(kd, ids, teacher, 0.5)
        self.assertEqual(r["lm_head"]["share"], 0)
        self.assertGreater(r["blocks"]["share"], 0)
        d, k = kd(ids, teacher)
        (k + 0.5 * d).backward()
        norm = torch.cat([p.grad.flatten() for p in student.parameters()]).norm()
        self.assertAlmostEqual(r["all"]["combined_norm"], norm.item(), places=5)
        self.assertAlmostEqual(
            r["all"]["weighted_delta_norm"],
            0.5 * profile(kd, ids, teacher, 1)["all"]["weighted_delta_norm"],
        )
