"""Check the four archived CSVs, the experiment ledgers and the paired DPE runs."""

import argparse
import hashlib
from pathlib import Path
from statistics import mean

if __package__:
    from . import ablation_results, direction_sources, main_results
else:
    import ablation_results
    import direction_sources
    import main_results


ROOT = Path(__file__).resolve().parents[1]


def check_hashes():
    manifest = ROOT / "data" / "SHA256SUMS.txt"
    expected = {
        main_results.DEFAULT_DIR / "bank_ledger.csv",
        main_results.DEFAULT_DIR / "independent_rules.csv",
        direction_sources.DEFAULT_DATA,
        ablation_results.DEFAULT_DATA,
    }
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = ROOT / name
        if path not in expected:
            raise ValueError(f"Unexpected or duplicate manifest entry: {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {name}")
        expected.remove(path)
    if expected:
        raise ValueError(f"Missing manifest entries: {sorted(expected)}")


def verify():
    check_hashes()
    banks = main_results.read_banks(main_results.DEFAULT_DIR)
    directions = direction_sources.read_records(direction_sources.DEFAULT_DATA)
    ablations = ablation_results.read_records(ablation_results.DEFAULT_DATA)
    n_rules = sum(bank.count for bank in banks.values())
    if n_rules != 25_182:
        raise ValueError(f"Expected 25,182 independent evaluations, received {n_rules}")
    print(f"Table I: {len(banks)} banks, {n_rules:,} rules")

    # These two tables use the same DPE banks and separate fidelity samples.
    dpe_arm = next(k for k, v in ablation_results.CONFIGURATIONS.items() if v == "DPE")
    for seed, (calls, rules, _) in directions["DPE"].items():
        run = ablations[dpe_arm][seed]
        if (round(run[0] * 1000), run[4]) != (calls, rules):
            raise ValueError(f"Different DPE acquisition records at seed {seed}")
    print(f"Table VI: {len(directions)} sources, {sum(map(len, directions.values()))} runs")
    print(f"Table IX: {len(ablations)} configurations, {sum(map(len, ablations.values()))} runs")

    _, rules, pf = map(mean, zip(*directions["DPE"].values()))
    _, baseline, ref_pf = map(mean, zip(*directions["Direct-16"].values()))
    yield_gain = 100 * (rules / baseline - 1)
    if (round(yield_gain, 2), round(pf - ref_pf, 2)) != (23.25, 10.15):
        raise ValueError("Unexpected Table VI DPE versus Direct-16 results")
    print(f"Table VI, DPE vs Direct-16: {yield_gain:+.2f}% yield, {pf - ref_pf:+.2f} pp fidelity")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        verify()
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"Verification failed: {exc}\n")
