# DPE: Distill and Conquer for Local-Rule Extraction in the Hard-Label Setting

Code and archived measurements accompanying the DPE manuscript.

## What runs in this release

- Local classifier training, hard/soft knowledge distillation from local teacher weights,
  supervision ablations, checkpoint evaluation, supplied-rule audit, and automatic
  black-box Distill--Probe--Extract with counted top-1 queries.
- Offline recomputation of Tables I, VI and IX from the archived experimental measurements.

The local training pipeline is a compact implementation, **not a reproduction
of the paper's full budgeted campaign**. The complete online
Distill--Probe--Extract loop is included: warm-label student preparation,
chart discovery, paired-normal estimation, chart validation, chart pseudo-label
synthesis, student-proposed crossings, victim bracket refinement, victim
orientation, two-sided rule validation, deduplication, query accounting, and
independent ball-sampled evaluation. Both natural-label replay and chart-based
preparation are selectable. Watermark families, measured-event training, the
separate 20k--320k campaign, and remote prediction-service adapters are not
included. `code/algorithms/dpe.py` audits an existing bank;
`code/algorithms/extraction.py` discovers one. Archived-data scripts do not train
models or generate new measurements.

## Layout

```text
data/
  main/                  Table I bank ledgers and per-rule measurements
  ablation/              Tables VI and IX victim-level measurements
  README.md
  SHA256SUMS.txt
code/
  main.py                Unified command-line entry
  config.py              YAML configuration and validation
  configs/               Default, experiment, ablation, and extraction settings
  networks/              CNN teacher/student, MLP, ResNet-18/34
  datasets/              Fashion-MNIST, CIFAR-10, CelebA-8
  training/              Trainer, distillation, and losses
  algorithms/            Rule representation, supplied-rule audit, black-box extraction
  evaluation/            Accuracy, predictive fidelity, coverage
  experiments/           Local experiment and supervision ablations
  utils/                 Seeds, logs, checkpoints, JSON
analysis/                Archived statistics, verification, plots
tests/                   Regression and unit tests
requirements.txt
VALIDATION.md            Checks actually performed
SHA256SUMS.txt           Release checksums
```

## Installation

Tested on Python 3.10.8 with PyTorch 2.1.2 and torchvision 0.16.2.
Use an isolated Python environment:

```sh
python -m pip install -r requirements.txt
python code/main.py --help
```

The analysis summaries and their verification require only the Python standard
library. Network code requires PyTorch/torchvision; plots require Matplotlib.
No raw datasets or pretrained weights are bundled.

## Datasets and models

Downloads require explicit `--download`; otherwise only local files are read.
Supply `--data-root /path/to/dataset`.

- Fashion-MNIST: `FashionMNIST/raw/`, `raw/`, or a direct IDX directory.
  Train and test image/label pairs may be raw or gzipped. Values are in [0,1],
  without mean/variance normalization.
- CIFAR-10: torchvision's standard 50,000/10,000 split, RGB values in [0,1].
- CelebA-8: torchvision CelebA image/attribute files. The class is
  `Male + 2*Mouth_Slightly_Open + 4*Smiling`. The default samples 8,000
  images per class from all images with NumPy seed 30,000, shuffles the
  selected 64,000 images, and splits 60,000/4,000. This matches the original
  partition procedure; identical sample identities require identical source
  image order. Images are resized to 64 × 64. Generic official splits are
  separately available with `datasets.celeba.load(root, False, partition="official")`.

`networks.build_model(name, num_classes, in_channels, image_size)` returns logits.
The Fashion-MNIST teacher has 3 × 3 convolution widths 16/32 and a 96-unit
hidden layer. The student has 5 × 5 / 3 × 3 widths 12/24 and a 64-unit hidden
layer. Both use ReLU/max pooling, ten outputs, no dropout or batch normalization.
Small-image ResNets use a stride-one 3 × 3 stem with no initial max pooling.

The new local runner selects seeded subsets from these train/test splits and
records indices in `split_ids.json`. For CelebA these indices address the
balanced partition. The paper's separate preparation/extraction pools and
watermark-training protocol are not implemented by this runner.

## Configuration

YAML settings live in `code/configs/`. Data/output paths are relative to the
repository root unless absolute. A `--config` filename is relative to your
current directory. CLI options override YAML. Nonempty output directories are
rejected to prevent checkpoint overwrites.

Defaults use Adam, 30 epochs, batch size 256, learning rate 0.001 decaying to
0.00001 with a cosine schedule, and weight decay 0.0001. Teacher initialization
uses the run seed; each student uses seed + 200000.

## Local training and distillation

Short experiment on an already downloaded dataset:

```sh
python code/main.py experiment --config code/configs/main.yaml \
  --data-root /path/to/fashion-mnist --device cpu \
  --train-limit 2048 --eval-limit 256 \
  --teacher-epochs 3 --epochs 2 --output outputs/example
```

This trains a teacher with ground-truth labels, distills its hard predictions
into a student, and evaluates on held-out test images. Without sample limits
the full train/test split is used.

Run individual stages with new output directories:

```sh
python code/main.py train --data-root /path/to/fashion-mnist \
  --teacher-epochs 3 --output outputs/teacher

python code/main.py distill --data-root /path/to/fashion-mnist \
  --teacher-checkpoint outputs/teacher/model.pt --mode hard \
  --epochs 2 --output outputs/student

python code/main.py evaluate --data-root /path/to/fashion-mnist \
  --checkpoint outputs/student/model.pt \
  --teacher-checkpoint outputs/teacher/model.pt --output outputs/evaluation
```

Hard distillation uses cross entropy against the local teacher's argmax.
With `--mode soft`, the loss is
`alpha * temperature^2 * KL(teacher || student) + (1-alpha) * CE(labels)`.
The local teacher is frozen.

Outputs include `model.pt`, `metrics.json`, `history.csv`, `config.json`,
and `split_ids.json`. Checkpoints include architecture metadata and CPU
state dictionaries, loaded with `weights_only=True` and strict matching.
Counts distinguish optimizer updates, training exposures, teacher inputs in
training, and teacher inputs in evaluation. They are local model evaluations,
not the paper's attack-query budgets.

## Local supervision ablations

```sh
python code/main.py ablation --config code/configs/ablation.yaml \
  --data-root /path/to/fashion-mnist --device cpu \
  --train-limit 2048 --eval-limit 256 \
  --teacher-epochs 3 --epochs 2 --output outputs/ablation_example
```

One teacher is shared across ground-truth, hard-label, and soft-label student
treatments. Image subsets, student initializations, and batch order are matched.
These new three-arm comparisons are separate from the historical Table IX arms.

## Black-box rule extraction

The `extract` command treats a local checkpoint as a target that returns only a
top-1 label per input. It does not read target logits, gradients, weights, or
architecture inside the extraction procedure. The target wrapper counts every
submitted input, including failed attempts, repeated inputs, and validation rows.

```sh
python code/main.py extract --config code/configs/extraction.yaml \
  --data-root /path/to/fashion-mnist --device cpu \
  --teacher-checkpoint outputs/teacher/model.pt \
  --warm-limit 4096 --queries 8000 --candidates 24 \
  --epochs 5 --output outputs/extraction
```

The command performs the following steps:

1. Query the target once for each warm image. With `--preparation charts`, also
   search public endpoint pairs for victim class changes, refine each bracket,
   estimate a paired-label seed normal, orient it with victim labels, validate
   the chart, and synthesize pseudo-labeled rows around the chart. Otherwise use
   natural-label replay. Both paths train and freeze one student.
   `--student-checkpoint` reuses a frozen student, but `--teacher-checkpoint` is
   still required as the target. When a student is loaded, its earlier
   preparation cost is not included in `--queries`; account for that separately.
2. Draw unlabeled public images, form endpoint pairs, locate student crossings by
   offline bisection, and rank them by the student margin score.
3. For each ranked candidate, expand a victim endpoint bracket, refine it by
   pair-preserving bisection, and obtain a direction from the frozen student's
   class-margin gradient at the victim anchor.
4. Query `p ± rho n` to orient the direction, then test the half-space rule on
   `v` fresh inputs per side with the paper's balanced-accuracy gate.
5. Deduplicate within a class pair using an anchor distance of 0.024 and a
   sign-aligned cosine of 0.995.

`--queries` is the total acquisition cap. Warm queries, chart searches, chart
normal probes, chart validation, bisections, orientation, failed candidates,
and rule validation rows all consume it.
`metrics.json` separates `actual_calls_by_role`, `actual_calls`, retained rules,
and rejected-attempt costs. If the full `2v` validation batch does not fit, the
attempt stops before those calls are made.

Outputs are `queries.csv` (the counted transcript), `metrics.json`; when charts
are accepted, `charts.npz` and `chart_metrics.json`; and, when at least one rule
is accepted, `rules.npz` (the bank in the format used by the `rules` command)
and `validation_samples.npz` (the per-rule directional rows and labels). Independent
ball-sampled fidelity at radius 0.012 is reported separately in
`independent_evaluation`; those calls are outside the acquisition cap, matching
the paper's separation of acquisition and research evaluation.

`--preparation charts` is the paper's chart policy. `--preparation replay` is the
matched-candidate natural-label variant. Measured-event training,
watermark-specific pools, and the paper's multi-cap query campaign are not
implemented.

## Supplied-rule evaluation

A NumPy `.npz` rule file must contain:

| Array | Shape | Meaning |
| --- | --- | --- |
| `anchors` | R × D | Flattened image anchors in [0,1] |
| `normals` | R × D | Nonzero directions, normalized on load |
| `classes` | R × 2 | Negative-side, positive-side class labels |
| `radii` | R | Positive Euclidean support radii |

The nearest eligible anchor is selected. Distance ties prefer the lower row.
Points on the hyperplane receive the positive-side class. Third-class
predictions count as errors. Zero coverage gives `covered_rule_pf: null`.

```sh
python code/main.py rules --data-root /path/to/fashion-mnist \
  --checkpoint outputs/teacher/model.pt --rule-bank /path/to/rules.npz \
  --output outputs/rule_audit
```

This command evaluates a supplied bank. Use `extract` to discover one. It measures
coverage and agreement on dataset test images against local model weights.
It does not estimate independent ball-sampled fidelity. Archived Table I CSVs
contain quality measurements, not the rule geometries.

## Archived paper results

```sh
python analysis/verify_results.py
python analysis/main_results.py > table_i.csv
python analysis/direction_sources.py > table_vi.csv
python analysis/ablation_results.py > table_ix.csv
python analysis/plot_results.py --output-dir outputs/figures
sha256sum -c data/SHA256SUMS.txt
```

Table I has 18 banks and 25,182 rule evaluations. Quality is averaged within a
bank and then across the three equally weighted model seeds. Third-class
labels count as errors. Qualifying rules reach 70% on both independent rule
fidelity and two-class balanced accuracy.

Tables VI and IX contain 21 and 63 victim-level rows. Their DPE banks share
acquisition counts but use separate evaluation samples, explaining fidelities
of 63.79% and 63.85%. See `data/README.md` for data fields and denominators.

## Tests

```sh
PYTHONPATH=code python -m unittest discover -s tests -v
sha256sum -c SHA256SUMS.txt
```

Tests cover gradients, parameter updates, IDX parsing, splits, deterministic
training, teacher freezing, checkpoint round-trips, losses, rule support,
third-class errors, query-budget refusal, bisection, orientation, the validation
gate, deduplication, extraction output, and malformed archived records. No
downloads are needed.
Real-image short-run checks are documented in `VALIDATION.md`. They do not
establish the manuscript's full-budget results.

## Citation and license

Please cite the manuscript by its full title:
*Distill–Probe–Extract: Distill and Conquer for Local-Rule Extraction in the
Hard-Label Setting*. This release is MIT-licensed. Dataset use is subject
to the providers' terms; no images or original model weights are redistributed.
