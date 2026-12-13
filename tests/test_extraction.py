"""Unit checks for counted probing, bisection, gating and extraction."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

import numpy as np
import torch

from algorithms.extraction import (
    ExtractionConfig, LabelOracle, QueryBudgetExceeded, chart_summary,
    directional_samples, evaluate_rules, extract_rules, find_charts,
    orient_direction, refine_pair, save_extraction, student_direction,
    synthesize_chart_rows, validate_rule)
from algorithms.rules import RuleBank


class LinearStudent(torch.nn.Module):
    """Logits whose class-1 minus class-0 margin is linear in the input."""

    def __init__(self, direction, scale=40.0):
        super().__init__()
        self.register_buffer("direction", torch.tensor(direction, dtype=torch.float32))
        self.scale = scale

    def forward(self, inputs):
        margin = self.scale * ((inputs - 0.5) @ self.direction)
        return torch.stack((-margin, margin), dim=1)


def first_coordinate_victim(inputs):
    return (np.asarray(inputs)[:, 0] >= 0.5).astype(np.int64)


def crossing_candidate(direction=(1.0, 0.0)):
    direction = np.asarray(direction, dtype=np.float64)
    point = np.array([0.5, 0.5])
    return {"p": point, "a": point - 0.1 * direction,
            "b": point + 0.1 * direction, "c_minus": 0, "c_plus": 1,
            "score": 0.0}


class ExtractionTests(unittest.TestCase):
    def test_oracle_counts_actual_calls_and_refuses_partial_batches(self):
        oracle = LabelOracle(first_coordinate_victim, 2, 2)
        self.assertEqual(oracle.one([0.9, 0.1], "warm"), 1)
        self.assertEqual(oracle.calls, 1)
        with self.assertRaises(QueryBudgetExceeded):
            oracle.query([[0.1, 0.1], [0.9, 0.1]], "probe")
        self.assertEqual(oracle.calls, 1)
        self.assertEqual(oracle.summary()["actual_calls_by_role"], {"warm": 1})

    def test_third_class_midpoint_rejects_bracket(self):
        def victim(inputs):
            x = np.asarray(inputs)[:, 0]
            return np.where(x < 0.2, 0, np.where(x < 0.6, 2, 1))

        oracle = LabelOracle(victim, 3, 20)
        result = refine_pair(oracle, [0.1, 0.5], [0.7, 0.5], 0, 1,
                             ExtractionConfig(), "third")
        self.assertFalse(result["verified"])
        self.assertEqual(result["reason"], "third_class_midpoint")
        self.assertEqual(result["third_class"], 2)

    def test_orientation_accepts_reversal_and_rejects_third_class(self):
        cfg = ExtractionConfig()
        oracle = LabelOracle(first_coordinate_victim, 2, 20)
        normal, evidence = orient_direction(
            oracle, np.array([0.5, 0.5]), np.array([1.0, 0.0]), 0, 1,
            cfg, "orient")
        self.assertIsNotNone(normal)
        self.assertGreater(normal[0], 0)
        self.assertEqual(evidence["negative_label"], 0)

        def three_class(inputs):
            return np.full(len(inputs), 2, dtype=np.int64)

        oracle = LabelOracle(three_class, 3, 20)
        normal, evidence = orient_direction(
            oracle, np.array([0.5, 0.5]), np.array([1.0, 0.0]), 0, 1,
            cfg, "orient")
        self.assertIsNone(normal)
        self.assertEqual(evidence["reason"], "orientation_third_class")

    def test_validation_gate_accepts_aligned_rule_and_rejects_shifted_rule(self):
        cfg = ExtractionConfig(validation_per_side=20)
        rng = np.random.default_rng(1)
        oracle = LabelOracle(first_coordinate_victim, 2, 200)
        accepted = validate_rule(
            oracle, np.array([0.5, 0.5]), np.array([1.0, 0.0]), 0, 1,
            cfg, rng, "aligned")
        self.assertTrue(accepted["accepted"])
        self.assertGreaterEqual(accepted["balanced_accuracy"], 0.8)

        # A normal tangent to the victim boundary cannot classify either side.
        rng = np.random.default_rng(2)
        oracle = LabelOracle(first_coordinate_victim, 2, 200)
        rejected = validate_rule(
            oracle, np.array([0.5, 0.5]), np.array([0.0, 1.0]),
            0, 1, cfg, rng, "diagonal")
        self.assertFalse(rejected["accepted"])
        self.assertEqual(rejected["reason"], "validation_gate_rejected")

    def test_chart_discovery_synthesis_and_summary(self):
        cfg = ExtractionConfig(
            charts=1, chart_attempts=20, chart_probes=6,
            validation_per_side=20, pseudo_points=8, pseudo_repeats=2)
        pool = np.random.default_rng(0).uniform(size=(200, 2))
        oracle = LabelOracle(first_coordinate_victim, 2, 2000)
        charts, attempts = find_charts(
            oracle, pool, cfg, np.random.default_rng(1))
        self.assertGreaterEqual(len(charts), 1)
        self.assertTrue(any(row["accepted"] for row in attempts))
        inputs, labels = synthesize_chart_rows(
            np.random.default_rng(2), charts, cfg)
        self.assertEqual(
            inputs.shape,
            (len(charts) * cfg.pseudo_points * cfg.pseudo_repeats, 2))
        self.assertEqual(set(labels.tolist()), {0, 1})
        json.dumps(chart_summary(charts[0]))

    def test_student_gradient_direction(self):
        student = LinearStudent([2.0, -1.0])
        normal, margin = student_direction(
            student, np.array([0.5, 0.5]), 0, 1, "cpu")
        expected = np.array([2.0, -1.0]) / np.sqrt(5)
        np.testing.assert_allclose(normal, expected, atol=1e-6)
        self.assertAlmostEqual(margin, 0.0, places=6)

    def test_end_to_end_extraction_and_deduplication(self):
        cfg = ExtractionConfig(validation_per_side=20)
        oracle = LabelOracle(first_coordinate_victim, 2, 600)
        student = LinearStudent([1.0, 0.0])
        rules, attempts = extract_rules(
            oracle, student, [crossing_candidate(), crossing_candidate()],
            cfg, "cpu", seed=3)
        self.assertEqual(len(rules), 1)
        self.assertEqual([row["reason"] for row in attempts],
                         ["accepted", "accepted_duplicate"])
        self.assertEqual(attempts[1]["duplicate_of"], attempts[0]["ident"])

    def test_budget_stops_before_validation_batch(self):
        cfg = ExtractionConfig(validation_per_side=40)
        # Search, bisection and orientation fit; 80 validation rows do not.
        oracle = LabelOracle(first_coordinate_victim, 2, 30)
        rules, attempts = extract_rules(
            oracle, LinearStudent([1.0, 0.0]), [crossing_candidate()],
            cfg, "cpu", seed=3)
        self.assertEqual(rules, [])
        self.assertTrue(attempts[0]["reason"].startswith("insufficient_budget_"))
        self.assertLessEqual(oracle.calls, oracle.limit)

    def test_save_writes_loadable_bank_and_metrics(self):
        cfg = ExtractionConfig(validation_per_side=20)
        oracle = LabelOracle(first_coordinate_victim, 2, 600)
        rules, attempts = extract_rules(
            oracle, LinearStudent([1.0, 0.0]), [crossing_candidate()],
            cfg, "cpu", seed=4)
        with tempfile.TemporaryDirectory() as tmp:
            metrics = save_extraction(
                Path(tmp), rules, attempts, oracle,
                {"protocol": "unit", "warm_queries": 0}, [crossing_candidate()],
                cfg, "synthetic")
            bank = RuleBank.load(Path(tmp) / "rules.npz")
            self.assertEqual(len(bank.anchors), 1)
            self.assertEqual(json.loads(
                (Path(tmp) / "metrics.json").read_text())["unique_rules"], 1)
            self.assertEqual(metrics["accounting"]["actual_calls"], oracle.calls)
            independent = evaluate_rules(
                first_coordinate_victim, 2, rules, cfg,
                np.random.default_rng(5), points=20)
            self.assertEqual(independent["rules"], 1)
            self.assertGreaterEqual(independent["mean_rule_pf"], 0.9)


if __name__ == "__main__":
    unittest.main()
