"""Regression and rejection tests for archived numerical results."""

import contextlib
import csv
import io
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import ablation_results, direction_sources, main_results, verify_results


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def write_rows(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.temp = Path(self.temporary.name)

    def direction_file(self, change):
        columns, rows = read_rows(direction_sources.DEFAULT_DATA)
        change(rows)
        target = self.temp / "directions.csv"
        write_rows(target, columns, rows)
        return target

    def test_archived_results_match_published_claims(self):
        banks = main_results.read_banks(main_results.DEFAULT_DIR)
        self.assertEqual(len(banks), 18)
        self.assertEqual(sum(bank.count for bank in banks.values()), 25182)
        summary = list(main_results.summary(banks))
        self.assertEqual([row[4] for row in summary[::2]], ["2.23", "2.11", "2.03"])
        self.assertEqual([row[5] for row in summary[::2]], ["63.10", "66.56", "63.45"])
        self.assertEqual([row[8] for row in summary[::2]], [884, 919, 697])
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            verify_results.verify()
        self.assertIn("+23.25% yield, +10.15 pp fidelity", stdout.getvalue())

    def test_table_vi_missing_seed_is_rejected(self):
        path = self.direction_file(lambda rows: rows.pop())
        with self.assertRaisesRegex(ValueError, "missing victim"):
            direction_sources.read_records(path)

    def test_table_vi_duplicate_seed_is_rejected(self):
        path = self.direction_file(lambda rows: rows.append(dict(rows[0])))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            direction_sources.read_records(path)

    def test_table_vi_invalid_fidelity_is_rejected(self):
        for value in ["-0.1", "100.1", "nan", "inf"]:
            with self.subTest(value=value):
                path = self.direction_file(lambda rows: rows[0].update(independent_rule_pf_pct=value))
                with self.assertRaisesRegex(ValueError, "invalid fidelity"):
                    direction_sources.read_records(path)

    def test_table_vi_inconsistent_evaluation_cost_is_rejected(self):
        path = self.direction_file(lambda rows: rows[0].update(evaluation_calls="1"))
        with self.assertRaisesRegex(ValueError, "evaluation count"):
            direction_sources.read_records(path)

    def test_table_vi_over_budget_is_rejected(self):
        path = self.direction_file(lambda rows: rows[0].update(actual_calls="80001"))
        with self.assertRaisesRegex(ValueError, "acquisition count"):
            direction_sources.read_records(path)

    def test_table_ix_missing_seed_is_rejected(self):
        columns, rows = read_rows(ablation_results.DEFAULT_DATA)
        path = self.temp / "ablations.csv"
        write_rows(path, columns, rows[:-1])
        with self.assertRaisesRegex(ValueError, "missing victim"):
            ablation_results.read_records(path)

    def test_table_ix_duplicate_seed_is_rejected(self):
        columns, rows = read_rows(ablation_results.DEFAULT_DATA)
        path = self.temp / "ablations.csv"
        write_rows(path, columns, rows + [dict(rows[0])])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            ablation_results.read_records(path)

    def test_table_ix_incorrect_rule_rate_is_rejected(self):
        columns, rows = read_rows(ablation_results.DEFAULT_DATA)
        rows[0]["rules_per_1k_actual_calls"] = "0.00001"
        path = self.temp / "ablations.csv"
        write_rows(path, columns, rows)
        with self.assertRaisesRegex(ValueError, "yield disagrees"):
            ablation_results.read_records(path)

    def test_table_i_missing_bank_is_rejected(self):
        columns, rows = read_rows(main_results.DEFAULT_DIR / "bank_ledger.csv")
        write_rows(self.temp / "bank_ledger.csv", columns, rows[:-1])
        with self.assertRaisesRegex(ValueError, "one 320k bank"):
            main_results.read_banks(self.temp)

    def test_table_i_duplicate_rule_is_rejected(self):
        shutil.copyfile(main_results.DEFAULT_DIR / "bank_ledger.csv", self.temp / "bank_ledger.csv")
        columns, rows = read_rows(main_results.DEFAULT_DIR / "independent_rules.csv")
        write_rows(self.temp / "independent_rules.csv", columns, [rows[0], dict(rows[0])])
        with self.assertRaisesRegex(ValueError, "invalid rule identifier"):
            main_results.read_banks(self.temp)

    def test_table_i_third_class_fidelity_constraint_is_enforced(self):
        shutil.copyfile(main_results.DEFAULT_DIR / "bank_ledger.csv", self.temp / "bank_ledger.csv")
        columns, rows = read_rows(main_results.DEFAULT_DIR / "independent_rules.csv")
        rows[0].update(rule_pf="1.0", third_class_count="1", negative_count="39", positive_count="40")
        write_rows(self.temp / "independent_rules.csv", columns, [rows[0]])
        with self.assertRaisesRegex(ValueError, "Invalid independent measurements"):
            main_results.read_banks(self.temp)

    def test_hashes_detect_modified_data(self):
        shutil.copytree(ROOT / "data", self.temp / "data")
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(verify_results, "ROOT", self.temp))
            stack.enter_context(mock.patch.object(main_results, "DEFAULT_DIR", self.temp / "data/main"))
            stack.enter_context(mock.patch.object(direction_sources, "DEFAULT_DATA", self.temp / "data/ablation/direction_sources.csv"))
            stack.enter_context(mock.patch.object(ablation_results, "DEFAULT_DATA", self.temp / "data/ablation/three_victim_factorial.csv"))
            verify_results.check_hashes()
            with (self.temp / "data/main/bank_ledger.csv").open("ab") as stream:
                stream.write(b"\n")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                verify_results.check_hashes()

    def test_scripts_work_outside_repository(self):
        for script, row_count in [("main_results.py", 6), ("direction_sources.py", 7), ("ablation_results.py", 21)]:
            with self.subTest(script=script):
                result = subprocess.run([sys.executable, "-B", str(ROOT / "analysis" / script)],
                                        cwd=self.temp, text=True, capture_output=True, check=True)
                self.assertEqual(len(list(csv.DictReader(io.StringIO(result.stdout)))), row_count)


if __name__ == "__main__":
    unittest.main()
