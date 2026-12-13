"""Metrics for fixed rule predictions on an explicitly supplied input set."""

import numpy as np


def rule_metrics(bank, inputs, target_labels):
    labels = np.asarray(target_labels)
    if labels.shape != (len(inputs),) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Target labels must be one integer per input")
    if (labels < 0).any():
        raise ValueError("Target labels must be nonnegative")
    chosen, predicted = bank.assign(inputs)
    hits = chosen >= 0
    hit_count = int(hits.sum())
    correct = int((predicted[hits] == labels[hits]).sum())
    third = int((~(bank.classes[chosen[hits]] == labels[hits, None]).any(axis=1)).sum())
    return {"samples": len(labels), "covered": hit_count, "correct": correct,
            "coverage": None if not len(labels) else hit_count / len(labels),
            "covered_rule_pf": None if not hit_count else correct / hit_count,
            "third_class_count": third,
            "rule_selection": "nearest eligible anchor; ties prefer lowest array row"}
