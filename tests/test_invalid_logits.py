"""Non-finite output must never turn into apparently correct predictions."""

import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from algorithms.rules import RuleBank
from algorithms.dpe import audit_rules
from evaluation.accuracy import evaluate
from utils.predictions import validate_logits


class InvalidClassifier(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, inputs):
        return torch.full((len(inputs), 2), self.value)


class LogitTests(unittest.TestCase):
    def test_nonfinite_classifier_and_teacher_are_rejected(self):
        data = TensorDataset(torch.zeros(3, 1, 2, 2), torch.zeros(3, dtype=torch.long))
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaises(FloatingPointError):
                evaluate(InvalidClassifier(value), DataLoader(data))
            with self.assertRaises(FloatingPointError):
                evaluate(InvalidClassifier(0.0), DataLoader(data), teacher=InvalidClassifier(value))

    def test_rule_audit_rejects_nonfinite_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rules.npz"
            RuleBank([[0, 0, 0, 0]], [[1, 0, 0, 0]], [[0, 1]], [0.1]).save(path)
            data = TensorDataset(torch.zeros(3, 1, 2, 2), torch.zeros(3, dtype=torch.long))
            with self.assertRaises(FloatingPointError):
                audit_rules(path, InvalidClassifier(float("nan")), data)

    def test_malformed_logit_shapes_are_rejected(self):
        for value in (None, torch.zeros(3), torch.zeros(2, 1),
                      torch.zeros(3, 2), torch.zeros(2, 2, dtype=torch.long)):
            with self.assertRaises(ValueError):
                validate_logits(value, 2)
