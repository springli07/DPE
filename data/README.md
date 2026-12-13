# Archived measurements

These CSVs contain the Fashion-MNIST measurements used in Tables I, VI and IX of the DPE manuscript. Each table covers victim seeds 6, 7 and 8. The records preserve the original numeric precision. Training data, images and weights are separate from these summaries.

| File | Data rows | Unit and purpose |
| --- | ---: | --- |
| [main/bank_ledger.csv](main/bank_ledger.csv) | 18 | One bank for each family, method and seed in Table I |
| [main/independent_rules.csv](main/independent_rules.csv) | 25,182 | One independently evaluated rule in a Table I bank |
| [ablation/direction_sources.csv](ablation/direction_sources.csv) | 21 | Seven direction sources on three Blended models in Table VI |
| [ablation/three_victim_factorial.csv](ablation/three_victim_factorial.csv) | 63 | Twenty-one configurations on three Blended models in Table IX |

## Table I

Join the ledger and the per-rule records on `scheme`, `method`, `seed` and `budget`. Rule identifiers are local to each bank. The three schemes are Patch, Blended and Content/mask. The method codes `dpe` and `direct` denote DPE and Direct-128. Each separately prepared bank has a ceiling of 320,000 calls including preparation.

Each rule has 80 fresh evaluation samples at the nominal radius of 0.012. The `rule_pf` and `balanced_accuracy` fields are fractions. Third-class observations count as fidelity errors. Balanced accuracy is blank when either designated class is absent. A rule qualifies for the descriptive joint threshold when both values reach 0.70. The analysis first averages within a bank and then gives the three seeds equal weight.

## Tables VI and IX

The 80,000-call budget includes preparation. Each independently evaluated rule has 128 fresh samples. Columns ending in `_pct` use percentages. Student accuracy measures agreement with ground truth. Clean and trigger fidelity measure student agreement with the target on natural and marked inputs, respectively. Independent rule fidelity measures local rule predictions.

Table IX uses the archived `arm` values. The mapping to paper labels is in `analysis/ablation_results.py`. The DPE rows in Tables VI and IX share the same acquisition counts but use different independent samples, yielding mean fidelity of 63.79% and 63.85%, respectively.

## Verification

Run these commands from the repository root.

```sh
python analysis/verify_results.py
python analysis/main_results.py > table_i.csv
python analysis/direction_sources.py > table_vi.csv
python analysis/ablation_results.py > table_ix.csv
python analysis/plot_results.py --output-dir outputs/figures
```

Verification checks the four file hashes in `data/SHA256SUMS.txt`, the experiment ledgers and the paired DPE records. The first four scripts use the Python standard library. The optional plotting command requires Matplotlib and writes three PDFs with means and sample standard deviations across seeds. Each command reads archived measurements and runs offline.

## Regression tests

Run `python -m unittest discover -s tests -p test_analysis.py -v`. The tests
check the published summary values, execution from an unrelated working
directory, and rejection of missing seeds, duplicate records, invalid fidelity,
inconsistent evaluation counts, and altered data files. They use temporary
copies; the archived CSVs remain unchanged.
