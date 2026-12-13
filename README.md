# DPE: Distill and Conquer for Local-Rule Extraction in the Hard-Label Setting

Offline analysis code and archived measurements for Tables I, VI and IX of the DPE manuscript. The scripts in this repository read CSV summaries. They do not train models, query a classifier or generate new extraction measurements.

## Recompute and verify

Run from the repository root:

```sh
python analysis/verify_results.py
python analysis/main_results.py > table_i.csv
python analysis/direction_sources.py > table_vi.csv
python analysis/ablation_results.py > table_ix.csv
python -m unittest discover -s tests -p test_analysis.py -v
```

The above commands require only the Python standard library. To generate the optional plots, install Matplotlib and run `python analysis/plot_results.py --output-dir outputs/figures`. See [the archived data guide](data/README.md) for the file schema and units. The original root-level scripts and their original CSV paths remain available for older links.

## Main experiment · Table I

The experiment compares DPE and Direct-128 on Fashion-MNIST classifiers trained with Patch, Blended, and Content/mask watermarks. Each combination of method, watermark family, and victim seed has one separately prepared bank under a 320,000-query acquisition ceiling.

- `bank_ledger.csv` gives actual calls and accepted rule counts for the 18 banks.
- `independent_rules.csv` contains one row per rule (25,182 rows). Each rule was evaluated on 80 fresh samples from the clipped ball around its anchor at nominal radius 0.012.

The script checks each bank against the ledger and averages fidelity across rules within the bank. It then weights the three victim seeds equally and reports their sample standard deviation. A qualifying rule reaches 70% on both independent rule fidelity and two-class balanced accuracy. A rule with an undefined balanced accuracy cannot qualify.

| Family | DPE / Direct-128 rule count | DPE independent fidelity | Direct-128 independent fidelity |
| --- | ---: | ---: | ---: |
| Patch | 2.23 | 63.10% | 60.75% |
| Blended | 2.11 | 66.56% | 60.51% |
| Content/mask | 2.03 | 63.45% | 60.63% |

## Matched direction sources · Table VI

Seven direction estimators share the frozen candidate sequence, rule acceptance test and 80,000-query ceiling for each of three Blended victims. `data/direction_sources.csv` contains the 21 victim-level measurements. The script reports actual calls, distinct rules and independent rule fidelity in manuscript order, using the mean and sample standard deviation across victims.

The HSJA and Sign-OPT rows use a single local direction update from each cited method. Their suffixes count individual probes. Direct-16 and Direct-32 count probe pairs. Independent fidelity uses 128 fresh ball samples per accepted rule at nominal radius 0.012. DPE yields 540.7 rules on average, compared with 187.7 for HSJA-256. Their mean independent fidelities are 63.79% and 63.16%, respectively.

## Supervision and geometry ablations · Table IX

`three_victim_factorial.csv` records 21 configurations on each of three independently trained Blended victims (seeds 6–8) under an 80,000-query ceiling. The script reports means and sample standard deviations for each configuration, in paper order. The first row, DPE, uses public-transform supervision and natural-label replay. It gives **540.7 ± 9.1** unique rules and **63.85 ± 1.63%** independent rule fidelity. Independent fidelity in this experiment uses 128 fresh samples per rule.

Accuracy compares student predictions with ground truth. Clean PF and Trigger PF compare the student with the target on clean and marked images. Independent rule fidelity compares the extracted rules with the target on samples drawn after the bank was frozen.

Tables VI and IX use separate independent evaluation samples for the DPE bank. This accounts for the two DPE fidelity estimates (63.79% and 63.85%).

## Data integrity and license

From the repository root, run `sha256sum -c data/SHA256SUMS.txt` to verify the four input CSVs. The MIT license covers the analysis scripts.
