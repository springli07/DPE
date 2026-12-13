"""Plot rule count and independent fidelity from the three archived experiments."""

import argparse
from pathlib import Path
from statistics import mean, stdev

if __package__:
    from . import ablation_results, direction_sources, main_results
    from .verify_results import check_hashes
else:
    import ablation_results
    import direction_sources
    import main_results
    from verify_results import check_hashes


def experiments():
    banks = main_results.read_banks(main_results.DEFAULT_DIR)
    main = {}
    for family, label in main_results.FAMILIES.items():
        for method, name in (("dpe", "DPE"), ("direct", "Direct-128")):
            cohort = [banks[family, method, seed] for seed in main_results.SEEDS]
            main[f"{label} / {name}"] = [(b.count, 100 * b.fidelity) for b in cohort]
    yield "table_i", "Table I   |   Fashion-MNIST, 320k", main

    directions = direction_sources.read_records(direction_sources.DEFAULT_DATA)
    yield "table_vi", "Table VI   |   Blended direction sources, 80k", {
        key: [(v[1], v[2]) for v in runs.values()] for key, runs in directions.items()
    }

    ablation = ablation_results.read_records(ablation_results.DEFAULT_DATA)
    yield "table_ix", "Table IX   |   Blended ablations, 80k", {
        ablation_results.CONFIGURATIONS[arm]: [(v[4], v[6]) for v in runs.values()]
        for arm, runs in ablation.items()
    }


def draw(title, records, path):
    from matplotlib.figure import Figure

    height = 1.6 + 0.34 * len(records)
    fig = Figure(figsize=(9, height))
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.25, right=0.97, wspace=0.16, top=1 - 0.91/height, bottom=0.61/height)
    fig.suptitle(title, fontsize=13, y=1 - 0.15/height)
    for i, (label, runs) in enumerate(records.items()):
        color = "#087F8C" if label.split(" / ")[-1] == "DPE" else "#546784"
        for ax, values in zip(axes, zip(*runs)):
            ax.errorbar(mean(values), i, xerr=stdev(values), fmt="o", color=color,
                        markersize=5, capsize=3, linewidth=1.5)
    axes[0].set_yticks(range(len(records)))
    axes[0].set_yticklabels(records)
    axes[0].invert_yaxis()
    axes[0].set_xlim(left=0)
    for ax, subtitle in zip(axes, ("Distinct online rules", "Independent rule fidelity (%)")):
        ax.set_title(subtitle, fontsize=10, pad=10)
        ax.set_axisbelow(True)
        ax.grid(color="#E1E7EC", linewidth=0.6)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0, pad=7, labelsize=9)
    fig.text(0.5, 0.09/height, "Mean ± one sample SD across three victim seeds",
             ha="center", fontsize=9)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/figures"))
    args = parser.parse_args()
    check_hashes()
    import matplotlib
    matplotlib.rcParams["pdf.fonttype"] = 42
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, title, records in experiments():
        output = args.output_dir / f"{filename}.pdf"
        draw(title, records, output)
        print(output)


if __name__ == "__main__":
    main()
