"""Exercise the installed entry from an unrelated working directory."""

from pathlib import Path
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "code" / "main.py"


def command(*arguments):
    return subprocess.run([sys.executable, "-B", str(ENTRY), *map(str, arguments)],
                          cwd=tempfile.gettempdir(), capture_output=True, text=True,
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})


class EntryTests(unittest.TestCase):
    def test_missing_checkpoint_and_bad_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = command("distill", "--output", tmp)
            self.assertEqual(result.returncode, 1)
            self.assertIn("requires --teacher-checkpoint", result.stderr)
            result = command("train", "--epochs", "0", "--output", tmp)
            self.assertEqual(result.returncode, 1)
            self.assertIn("Invalid integer: epochs", result.stderr)

    def test_training_evaluation_and_overwrite_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            raw = tmp / "raw"
            raw.mkdir()
            for split, count in (("train", 4), ("t10k", 2)):
                # Generated fixtures, deliberately separate from paper data.
                (raw / (split + "-images-idx3-ubyte")).write_bytes(
                    struct.pack(">IIII", 2051, count, 28, 28)
                    + bytes((i * 37 + 19) % 256 for i in range(count * 784)))
                (raw / (split + "-labels-idx1-ubyte")).write_bytes(
                    struct.pack(">II", 2049, count) + bytes(range(count)))
            output = tmp / "train"
            args = ("train", "--data-root", raw, "--device", "cpu",
                    "--teacher-epochs", "1", "--threads", "1", "--output", output)
            result = command(*args)
            self.assertEqual(result.returncode, 0, result.stderr)
            metrics = json.loads((output / "metrics.json").read_text())
            self.assertEqual(metrics["optimizer_updates"], 1)
            evaluated = tmp / "eval"
            result = command("evaluate", "--data-root", raw, "--device", "cpu",
                             "--checkpoint", output / "model.pt", "--output", evaluated)
            self.assertEqual(result.returncode, 0, result.stderr)
            check = json.loads((evaluated / "metrics.json").read_text())
            self.assertEqual(check["accuracy_pct"], metrics["metrics"]["accuracy_pct"])
            result = command(*args)
            self.assertEqual(result.returncode, 1)
            self.assertIn("Output directory is not empty", result.stderr)

    def test_black_box_extraction_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            raw = tmp / "raw"
            raw.mkdir()
            for split, count in (("train", 8), ("t10k", 4)):
                (raw / (split + "-images-idx3-ubyte")).write_bytes(
                    struct.pack(">IIII", 2051, count, 28, 28)
                    + bytes((i * 37 + 19) % 256 for i in range(count * 784)))
                (raw / (split + "-labels-idx1-ubyte")).write_bytes(
                    struct.pack(">II", 2049, count) + bytes(range(count)))
            teacher = tmp / "teacher"
            result = command("train", "--data-root", raw, "--device", "cpu",
                             "--teacher-epochs", "1", "--threads", "1",
                             "--output", teacher)
            self.assertEqual(result.returncode, 0, result.stderr)
            output = tmp / "extract"
            result = command(
                "extract", "--data-root", raw, "--device", "cpu", "--threads", "1",
                "--teacher-checkpoint", teacher / "model.pt",
                "--warm-limit", "8", "--queries", "300", "--candidates", "2",
                "--candidate-pairs", "10", "--validation-per-side", "5",
                "--pool-limit", "4", "--epochs", "1", "--output", output)
            self.assertEqual(result.returncode, 0, result.stderr)
            metrics = json.loads((output / "metrics.json").read_text())
            self.assertEqual(metrics["protocol"],
                             "black_box_top1_distill_probe_extract")
            self.assertLessEqual(metrics["oracle"]["actual_calls"],
                                 metrics["query_budget"])
            self.assertTrue((output / "queries.csv").is_file())
            chart_output = tmp / "extract_charts"
            result = command(
                "extract", "--data-root", raw, "--device", "cpu", "--threads", "1",
                "--teacher-checkpoint", teacher / "model.pt",
                "--warm-limit", "8", "--queries", "300", "--candidates", "2",
                "--candidate-pairs", "10", "--validation-per-side", "5",
                "--pool-limit", "4", "--epochs", "1",
                "--preparation", "charts", "--charts", "1",
                "--chart-attempts", "2", "--chart-probes", "2",
                "--pseudo-points", "4", "--pseudo-repeats", "1",
                "--output", chart_output)
            self.assertEqual(result.returncode, 0, result.stderr)
            chart_metrics = json.loads(
                (chart_output / "metrics.json").read_text())
            self.assertEqual(chart_metrics["preparation"]["protocol"],
                             "chart_synthesis")
