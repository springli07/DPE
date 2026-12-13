"""Hard-label CE and soft-distribution distillation for local teachers."""

import torch.nn.functional as F
from utils.predictions import validate_logits


def training_loss(student_logits, labels, teacher_logits=None, mode="supervised",
                  temperature=2.0, alpha=1.0):
    validate_logits(student_logits, len(labels))
    if mode == "supervised":
        return F.cross_entropy(student_logits, labels)
    if teacher_logits is None:
        raise ValueError("Distillation requires local teacher logits")
    validate_logits(teacher_logits, len(labels))
    if teacher_logits.shape != student_logits.shape:
        raise ValueError("Teacher and student logit shapes must match")
    teacher_logits = teacher_logits.detach()
    if mode == "hard":
        return F.cross_entropy(student_logits, teacher_logits.argmax(dim=1))
    if mode == "soft":
        if temperature <= 0 or not 0 <= alpha <= 1:
            raise ValueError("Invalid temperature or alpha")
        kl = F.kl_div(
            F.log_softmax(student_logits / temperature, dim=1),
            F.softmax(teacher_logits / temperature, dim=1),
            reduction="batchmean",
        ) * temperature**2
        return alpha * kl + (1 - alpha) * F.cross_entropy(student_logits, labels)
    raise ValueError(f"Unknown supervision mode: {mode}")
