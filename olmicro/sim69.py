"""SimOPD response-level relational distillation (paired FIFO bank)."""

import torch
import torch.distributed as dist
import torch.nn.functional as F


def response_vectors(hidden, mask):
    z = F.normalize(hidden[:, -mask.shape[1] :].float(), dim=-1)
    weights = mask.float()
    return (z * weights.unsqueeze(-1)).sum(1) / weights.sum(1, keepdim=True).clamp_min(
        1
    )


def similarity_loss(student, teacher, student_bank, teacher_bank, temperature=0.1):
    s = (
        F.normalize(student.float(), dim=-1)
        @ F.normalize(student_bank.detach().float(), dim=-1).T
        / temperature
    ).log_softmax(-1)
    t = (
        F.normalize(teacher.detach().float(), dim=-1)
        @ F.normalize(teacher_bank.detach().float(), dim=-1).T
        / temperature
    ).log_softmax(-1)
    return (t.exp() * (t - s)).sum(-1).mean()


class Objective(torch.nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, tokens, mask, teacher_vectors, student_bank, teacher_bank):
        hidden = self.backbone(tokens, use_cache=False).last_hidden_state
        vectors = response_vectors(hidden, mask)
        loss = similarity_loss(vectors, teacher_vectors, student_bank, teacher_bank)
        return loss, vectors.detach()


@torch.no_grad()
def teacher_vectors(teacher, tokens, mask):
    return response_vectors(
        teacher.model(tokens, use_cache=False).last_hidden_state, mask
    )


@torch.no_grad()
def append_bank(bank, student, teacher, capacity=2048):
    # All ranks keep the same FIFO order and therefore the same objective.
    if dist.is_initialized():
        students = [torch.empty_like(student) for _ in range(dist.get_world_size())]
        teachers = [torch.empty_like(teacher) for _ in range(dist.get_world_size())]
        dist.all_gather(students, student.contiguous())
        dist.all_gather(teachers, teacher.contiguous())
        student, teacher = torch.cat(students), torch.cat(teachers)
    if bank is not None:
        student = torch.cat((bank[0], student))
        teacher = torch.cat((bank[1], teacher))
    return student.detach()[-capacity:].clone(), teacher.detach()[-capacity:].clone()
