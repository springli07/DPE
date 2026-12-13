"""Recompute Table IX from the 80k-query Blended Fashion-MNIST ablation."""

import argparse
import csv
import math
import statistics
import sys
from pathlib import Path


DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data" / "ablation" / "three_victim_factorial.csv"
VICTIM_SEEDS = {6, 7, 8}
CONFIGURATIONS = {
    "factor_t1_h0_c1_n1": "DPE",
    "full_dpe": "THCN",
    "factor_t1_h1_c1_n0": "THC",
    "factor_t1_h1_c0_n1": "THN",
    "factor_t1_h1_c0_n0": "TH",
    "factor_t1_h0_c1_n0": "TC",
    "factor_t1_h0_c0_n1": "TN",
    "factor_t1_h0_c0_n0": "T",
    "factor_t0_h1_c1_n1": "HCN",
    "factor_t0_h1_c1_n0": "HC",
    "factor_t0_h1_c0_n1": "HN",
    "factor_t0_h1_c0_n0": "H",
    "factor_t0_h0_c1_n1": "CN",
    "factor_t0_h0_c1_n0": "C",
    "factor_t0_h0_c0_n1": "N",
    "factor_t0_h0_c0_n0": "None",
    "no_natural_supervision": "NW",
    "no_chart_tangent": "NT",
    "chart_endpoints_only": "EP",
    "no_student_bisection": "MP",
    "no_candidate_ranking": "RO",
}
METRICS = (
    "calls_k", "accuracy_pct", "clean_pf_pct", "trigger_pf_pct",
    "unique_rules", "rules_per_1k", "independent_rule_pf_pct",
)


def read_records(path):
    groups = {arm: {} for arm in CONFIGURATIONS}
    setup_by_seed = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            arm, seed = row["arm"], int(row["seed"])
            if (row["scheme"], int(row["budget"])) != ("blended", 80000):
                raise ValueError(f"unexpected dataset or budget at {arm}, seed {seed}")
            if arm not in groups or seed not in VICTIM_SEEDS or seed in groups[arm]:
                raise ValueError(f"unexpected or duplicate record at {arm}, seed {seed}")
            calls = int(row["actual_attack_calls"])
            setup = int(row["setup_calls"])
            rules = int(row["unique_online_rules"])
            if not 0 < setup <= calls <= 80000 or setup_by_seed.setdefault(seed, setup) != setup:
                raise ValueError(f"inconsistent preparation cost at {arm}, seed {seed}")
            if rules <= 0 or int(row["independent_rule_points"]) != rules * 128:
                raise ValueError(f"unexpected evaluation size at {arm}, seed {seed}")
            rate = 1000 * rules / calls
            if not math.isclose(rate, float(row["rules_per_1k_actual_calls"])):
                raise ValueError(f"rule yield disagrees with ledger at {arm}, seed {seed}")
            percentages = [float(row[key]) for key in (
                "accuracy_pct", "clean_pf_pct", "trigger_pf_pct", "independent_rule_pf_pct"
            )]
            if not all(0 <= pct <= 100 for pct in percentages):
                raise ValueError(f"invalid percentage at {arm}, seed {seed}")
            accuracy, clean, trigger, independent = percentages
            groups[arm][seed] = (calls / 1000, accuracy, clean, trigger, rules, rate, independent)
    for arm, records in groups.items():
        if set(records) != VICTIM_SEEDS:
            raise ValueError(f"missing victim measurements for {arm}")
    return groups


def write_summary(groups, stream):
    writer = csv.writer(stream, lineterminator="\n")
    columns = [f"{metric}_{stat}" for metric in METRICS for stat in ("mean", "sample_sd")]
    writer.writerow(["configuration", "n_victims", *columns])
    for arm, label in CONFIGURATIONS.items():
        runs = groups[arm].values()
        summary = []
        for metric, values in zip(METRICS, zip(*runs)):
            digits = 1 if metric == "unique_rules" else 2
            summary.extend(f"{value:.{digits}f}" for value in
                           (statistics.mean(values), statistics.stdev(values)))
        writer.writerow([label, len(runs), *summary])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="three-victim factorial CSV")
    args = parser.parse_args()
    try:
        groups = read_records(args.data)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Could not read the ablation data: {exc}\n")
    write_summary(groups, sys.stdout)


if __name__ == "__main__":
    main()
