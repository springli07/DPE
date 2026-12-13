"""Recompute Table I from the separately prepared 320k Fashion-MNIST rule banks."""

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev


FAMILIES = {"patch": "Patch", "blended": "Blended", "content": "Content/mask"}
METHODS = ("dpe", "direct")
SEEDS = ("6", "7", "8")
DEFAULT_DIR = Path(__file__).resolve().parents[1] / "data" / "main"
CAP = 320_000
CUTOFF = 0.70


@dataclass(frozen=True)
class Bank:
    count: int
    fidelity: float
    balanced_accuracy: float
    qualifying: int


def bank_key(row):
    return row["scheme"], row["method"], row["seed"]


def read_banks(data_dir):
    with (data_dir / "bank_ledger.csv").open(newline="", encoding="utf-8") as stream:
        expected = {}
        for row in csv.DictReader(stream):
            if int(row["budget"]) != CAP:
                continue
            key = bank_key(row)
            calls, count = int(row["actual_calls"]), int(row["unique_online_rules"])
            if key in expected or not 0 < calls <= CAP or count <= 0:
                raise ValueError(f"Invalid ledger entry for {key}")
            expected[key] = count

    grid = {(family, method, seed) for family in FAMILIES for method in METHODS for seed in SEEDS}
    if set(expected) != grid:
        raise ValueError("Expected one 320k bank per family, method, and seed")

    records = {key: {} for key in expected}
    with (data_dir / "independent_rules.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key, rule_id = bank_key(row), row["rule_id"]
            if key not in records or not rule_id or rule_id in records[key]:
                raise ValueError(f"Unknown bank or invalid rule identifier for {key}, {rule_id}")
            if (int(row["budget"]) != CAP or float(row["scale"]) != 1
                    or row["candidate_normal_independent"] != "True"
                    or row["acceptance_samples_reused"] != "False"):
                raise ValueError(f"Unexpected evaluation protocol for {key}, {rule_id}")
            total = int(row["sample_count"])
            neg, pos, third = (int(row[name]) for name in
                               ("negative_count", "positive_count", "third_class_count"))
            pf = float(row["rule_pf"])
            ba = float(row["balanced_accuracy"]) if row["balanced_accuracy"] else None
            if (total != 80 or min(neg, pos, third) < 0 or neg + pos + third != total
                    or not 0 <= pf <= (neg + pos) / total
                    or (ba is None) != (min(neg, pos) == 0)
                    or (ba is not None and not 0 <= ba <= 1)):
                raise ValueError(f"Invalid independent measurements for {key}, {rule_id}")
            records[key][rule_id] = pf, ba

    banks = {}
    for key, rules in records.items():
        if len(rules) != expected[key]:
            raise ValueError(f"{key} has {len(rules)} rule measurements for {expected[key]} accepted rules")
        defined_ba = [ba for _, ba in rules.values() if ba is not None]
        qualifying = sum(pf >= CUTOFF and ba is not None and ba >= CUTOFF for pf, ba in rules.values())
        banks[key] = Bank(len(rules), mean(pf for pf, _ in rules.values()), mean(defined_ba), qualifying)
    return banks


def summary(banks):
    """Weight the three victim banks equally when averaging performance and qualifying shares."""
    for family, label in FAMILIES.items():
        cohorts = [[banks[family, method, seed] for seed in SEEDS] for method in METHODS]
        dpe, direct = cohorts
        ratio = sum(bank.count for bank in dpe) / sum(bank.count for bank in direct)
        for method, cohort in zip(("DPE", "Direct-128"), cohorts):
            pf = [100 * bank.fidelity for bank in cohort]
            yield_counts = [bank.count for bank in cohort]
            yield_sd = stdev(yield_counts)
            yield_mean = mean(yield_counts)
            yield_ratio = f"{ratio:.2f}" if method == "DPE" else ""
            yield (label, method, f"{yield_mean:.1f}", f"{yield_sd:.1f}", yield_ratio,
                   f"{mean(pf):.2f}", f"{stdev(pf):.2f}",
                   f"{100 * mean(bank.balanced_accuracy for bank in cohort):.2f}",
                   sum(bank.qualifying for bank in cohort), sum(yield_counts),
                   f"{100 * mean(bank.qualifying / bank.count for bank in cohort):.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("family", "method", "mean_rules", "sample_sd_rules", "dpe_to_direct_yield_ratio",
                     "mean_rule_pf_pct", "sample_sd_rule_pf_pct", "mean_two_class_ba_pct",
                     "qualifying_rules", "total_rules", "mean_qualifying_share_pct"))
    writer.writerows(summary(read_banks(args.data_dir)))


if __name__ == "__main__":
    main()
