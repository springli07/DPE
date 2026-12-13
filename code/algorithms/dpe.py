"""Audit supplied DPE-format rules against a local model on fixed evaluation data.

This module evaluates existing rules. It does not discover anchors, estimate
target boundaries, or implement the paper's online extraction process.
"""

import torch
from torch.utils.data import DataLoader
from algorithms.rules import RuleBank
from evaluation.fidelity import rule_metrics
from utils.predictions import checked_logits


def audit_rules(rule_file, model, dataset, device="cpu", batch_size=256):
    bank = RuleBank.load(rule_file)
    if not len(dataset):
        raise ValueError("Rule audit needs non-empty evaluation data")
    model.eval()
    total = covered = correct = third = 0
    with torch.inference_mode():
        for images, _ in DataLoader(dataset, batch_size=batch_size, shuffle=False):
            logits = checked_logits(model, images.to(device))
            if (bank.classes >= logits.shape[1]).any():
                raise ValueError("Rule class outside the classifier label set")
            labels = logits.argmax(dim=1).cpu().numpy()
            values = images.flatten(1).numpy()
            metrics = rule_metrics(bank, values, labels)
            total += metrics["samples"]
            covered += metrics["covered"]
            correct += metrics["correct"]
            third += metrics["third_class_count"]
    return {"protocol": "supplied_rules_on_local_evaluation_images",
            "samples": total, "local_model_evaluation_inputs": total,
            "rule_count": len(bank.anchors), "covered": covered, "correct": correct,
            "coverage": covered / total, "covered_rule_pf": correct / covered if covered else None,
            "third_class_count": third,
            "rule_selection": "nearest eligible anchor; ties prefer lowest array row"}
