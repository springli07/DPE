"""Summarize the matched-candidate direction comparison in Table VI."""

import argparse
import csv
import statistics
import sys
from pathlib import Path


DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data" / "ablation" / "direction_sources.csv"
SOURCES = (
    "Direct-16", "Direct-32", "HSJA-64", "HSJA-256",
    "Sign-OPT-64", "Sign-OPT-256", "DPE",
)
SEEDS = {6, 7, 8}
METRICS = ("actual_calls", "unique_rules", "independent_rule_pf_pct")


def read_records(path):
    groups = {source: {} for source in SOURCES}
    setup_by_seed = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            source = row["direction_source"]
            seed = int(row["seed"])
            if source not in groups or seed not in SEEDS or seed in groups[source]:
                raise ValueError(f"unexpected or duplicate measurement for {source}, seed {seed}")
            calls = int(row["actual_calls"])
            setup = int(row["setup_calls"])
            rules = int(row["unique_rules"])
            fidelity = float(row["independent_rule_pf_pct"])
            if not 0 < setup <= calls <= 80000 or setup_by_seed.setdefault(seed, setup) != setup:
                raise ValueError(f"inconsistent acquisition count for {source}, seed {seed}")
            if not 0 < rules <= calls or int(row["evaluation_calls"]) != 128 * rules:
                raise ValueError(f"inconsistent evaluation count for {source}, seed {seed}")
            if not 0 <= fidelity <= 100:
                raise ValueError(f"invalid fidelity percentage for {source}, seed {seed}")
            groups[source][seed] = calls, rules, fidelity
    for source, runs in groups.items():
        if set(runs) != SEEDS:
            raise ValueError(f"missing victim measurements for {source}")
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    groups = read_records(args.data)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    columns = [f"{metric}_{stat}" for metric in METRICS for stat in ("mean", "sample_sd")]
    writer.writerow(["direction_source", "n_victims", *columns])
    for source, runs in groups.items():
        fields = []
        for values, places in zip(zip(*runs.values()), (1, 1, 2)):
            fields.extend(f"{stat(values):.{places}f}" for stat in (statistics.mean, statistics.stdev))
        writer.writerow([source, len(runs), *fields])


if __name__ == "__main__":
    main()
