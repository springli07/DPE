import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

import numpy as np
from algorithms.rules import RuleBank
from evaluation.fidelity import rule_metrics
from evaluation.coverage import coverage


class RuleTests(unittest.TestCase):
    def setUp(self):
        self.bank = RuleBank([[0.5, 0.5]], [[2, 0]], [[0, 1]], [0.25])

    def test_exact_support_and_third_class(self):
        # Last point is outside the ball. A third class counts as an error.
        images = np.array([[0.25, 0.5], [0.5, 0.5], [0.7, 0.5], [1, 1]])
        rows, predicted = self.bank.assign(images)
        self.assertEqual(rows.tolist(), [0, 0, 0, -1])
        self.assertEqual(predicted.tolist(), [0, 1, 1, -1])
        metrics = rule_metrics(self.bank, images, np.array([0, 1, 2, 0]))
        self.assertEqual(metrics["covered"], 3)
        self.assertEqual(metrics["correct"], 2)
        self.assertEqual(metrics["third_class_count"], 1)
        self.assertEqual(metrics["covered_rule_pf"], 2/3)
        self.assertEqual(coverage(self.bank, images), 3/4)

    def test_nearest_eligible_not_nearest_ineligible(self):
        bank = RuleBank([[0.5, 0.5], [0.6, 0.5]], [[1, 0], [1, 0]], [[0, 1], [2, 3]], [0.001, 0.3])
        self.assertEqual(bank.assign([[0.51, 0.5]])[1].tolist(), [2])

    def test_tie_and_zero_coverage(self):
        bank = RuleBank([[0.5, 0.5], [0.5, 0.5]], [[1, 0], [1, 0]], [[0, 1], [2, 3]], [0.1, 0.1])
        self.assertEqual(bank.assign([[0.5, 0.5]])[1].tolist(), [1])
        metrics = rule_metrics(bank, [[0, 0]], np.array([0]))
        self.assertEqual(metrics["coverage"], 0)
        self.assertIsNone(metrics["covered_rule_pf"])

    def test_invalid_and_roundtrip(self):
        for normals in ([[0, 0]], [[np.nan, 1]]):
            with self.assertRaises(ValueError):
                RuleBank([[0.5, 0.5]], normals, [[0, 1]], [0.1])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rules.npz"
            self.bank.save(path)
            copy = RuleBank.load(path)
            np.testing.assert_array_equal(copy.normals, self.bank.normals)
            self.assertFalse(copy.anchors.flags.writeable)
