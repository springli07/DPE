"""Accuracy and teacher agreement use a common evaluation input stream."""

import torch
from utils.predictions import checked_logits


def evaluate(model, loader, device="cpu", teacher=None):
    was_training = model.training
    teacher_training = teacher.training if teacher is not None else False
    model.eval()
    if teacher is not None:
        teacher.eval()
    count = correct = agree = 0
    with torch.inference_mode():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            predicted = checked_logits(model, inputs).argmax(dim=1)
            count += len(labels)
            correct += int((predicted == labels).sum())
            if teacher is not None:
                agree += int((predicted == checked_logits(teacher, inputs).argmax(dim=1)).sum())
    model.train(was_training)
    if teacher is not None:
        teacher.train(teacher_training)
    if not count:
        raise ValueError("Evaluation loader is empty")
    return {"samples": count, "accuracy_pct": 100 * correct / count,
            "clean_pf_pct": None if teacher is None else 100 * agree / count,
            "teacher_evaluation_inputs": count if teacher is not None else 0}
