# Release validation

Validated on 2026-12-13 using Python 3.10.8, PyTorch 2.1.2+cu118,
torchvision 0.16.2+cu118, NumPy 1.26.4, PyYAML 6.0.1 and Matplotlib 3.9.0.
Neural-network validation used CPU with two threads, not CUDA.

## Automated checks

- 49 unit/regression tests passed. They cover network forwards, gradients
  and weight updates, Fashion-MNIST IDX/gzip parsing, CelebA attribute
  encoding and deterministic balanced indices, losses, frozen teacher
  weights, deterministic local training, checkpoint round-trips, rule
  selection/coverage/third-class handling, corrupt input rejection, CLI
  training/evaluation, output-overwrite rejection, query-budget refusal,
  pair-preserving bisection, third-class rejection, orientation, the
  balanced-accuracy gate, deduplication, chart discovery, chart synthesis,
  and black-box extraction output.
  Invalid classifier outputs must raise an error; they cannot be interpreted
  as an argmax label or reported as fidelity.
- All four archived CSV checksums matched the original release bytes.
- Archived results verify 18 Table I banks and 25,182 rule evaluations,
  seven Table VI sources / 21 runs, and 21 Table IX arms / 63 runs.
- All three archived-result plots were generated as PDFs.
- Command execution from an unrelated working directory was tested.
- Final archive contents were compared with the release directory and
  checked using the included SHA-256 manifest.
- The extracted final archive reproduced both Fashion-MNIST extraction runs:
  the 25-rule replay run (14,569 calls, 74.81% mean independent ball PF) and
  the 11-rule chart run (14,474 calls, 73.22%).

## Real-image local workflow

An independent extraction of the release candidate was used with already
downloaded Fashion-MNIST. No dataset downloads were made during validation.
The full loader exposed 60,000 training images and 10,000 test images.
Each short run used a seeded subset from those disjoint official splits.

| Command | Training images | Test images | Epochs | Result |
| --- | ---: | ---: | --- | --- |
| `train` | 512 | 64 | Teacher 1 | Passed |
| `experiment` | 4,096 | 256 | Teacher 3, hard student 2 | Passed |
| `distill` | 1,024 | 128 | Soft student 1, saved local teacher | Passed |
| `ablation` | 2,048 | 128 | Teacher 2, three students 1 each | Passed |
| `evaluate` | — | 256 | Reloaded experiment checkpoints | Passed |
| `rules` | — | 256 | Supplied one-rule fixture | Passed |
| `extract` | 8 warm | 4 pool | Student 1, replay 300-call cap | Passed |
| `extract` | 8 warm | 4 pool | Student 1, charts 300-call cap | Passed |

For the 4,096-image experiment, teacher loss fell from 1.998957 to 0.865555
and hard-student loss from 2.111697 to 1.366741.
Teacher test accuracy was 69.140625%; student accuracy was 62.5%, and
student–teacher agreement was 74.21875%. Re-evaluation from saved weights
gave identical results.

The teacher completed 48 optimizer updates. The student completed 32 updates,
8,192 training-image exposures, 8,192 local teacher evaluations for training,
and 256 local teacher evaluations for testing. The three ablation arms
used identical selected image indices.

The rule-audit check used an explicitly constructed fixture on a known test
image. One of 256 images was covered and its predicted class matched the
local teacher. This checks support and evaluation mechanics; it is not an
extracted scientific result or a rule-discovery experiment.

## Black-box extraction check

A separate short run used the local `extract` command with Fashion-MNIST.
The target was a teacher trained for 6 epochs on 20,000 images and evaluated
on 2,000 images (83.85% accuracy). The extractor received only top-1 labels
through `LabelOracle`.

| Quantity | Value |
| --- | ---: |
| Warm inputs queried | 12,000 |
| Student training epochs | 12 |
| Student training exposures | 144,000 |
| Target calls during student training | 0 |
| Total acquisition cap | 40,000 |
| Actual acquisition calls | 14,569 |
| Online calls after preparation | 2,569 |
| Ranked candidates | 40 |
| Accepted / unique rules | 25 / 25 |
| Rejected for no victim bracket | 14 |
| Rejected for a third midpoint class | 1 |
| Acceptance Rule PF | 100% (25 rules, 80 rows each) |
| Independent ball PF | 74.81% (128 rows per rule) |
| Independent balanced accuracy | 76.90% |
| Rules at or above 70% independent PF | 24 / 25 |
| Independent third-class rows | 0 |
| Independent evaluation calls (outside cap) | 3,200 |

The 25 banks cover 15 class-pair identities. Acceptance Rule PF uses the
directional rows that selected each rule. Independent Rule PF uses fresh
uniform Euclidean-ball samples at radius 0.012 and is therefore lower. The
run demonstrates that the release executes preparation, probing, orientation,
validation, deduplication and accounting end to end. It is not a replication
of the paper's 320k-query curves, watermark families, or multi-cap campaign.

A second check loaded an already distilled student with `--student-checkpoint`.
Eight ranked candidates used 690 target calls and produced 7 unique rules
(acceptance PF 100%, independent ball PF 75.45% over 64 points per rule).
The loaded student's earlier preparation cost is not included in that 690-call
figure; it must be charged separately.

## Chart-based complete DPE check

The complete preparation branch was run with `--preparation charts` using the
same target. Chart discovery used unlabeled test images only.

| Quantity | Value |
| --- | ---: |
| Warm queries | 12,000 |
| Chart attempts | 19 |
| Accepted / unique charts | 8 / 8 |
| Chart acquisition calls | 1,080 |
| Chart pseudo rows | 1,024 |
| Student training exposures | 156,288 |
| Total acquisition calls | 14,474 |
| Online calls after preparation | 1,394 |
| Accepted / unique rules | 11 / 11 |
| Acceptance Rule PF | 100% |
| Independent ball PF | 73.22% (128 rows per rule) |
| Independent balanced accuracy | 73.90% |
| Independent evaluation calls (outside cap) | 1,408 |

The chart run accepted all eight target charts after 19 attempts. Eight attempts
were rejected for a third midpoint class and three for same-label endpoints.
`charts.npz` and `chart_metrics.json` record the retained chart geometry and
validation. Student training used the weighted objective
`(1-lambda_E) CE_warm + lambda_E CE_chart` with `lambda_E = 0.5`.

## Limits of this validation

These are execution checks, not replications of manuscript performance.
The extractor implements natural-label replay and the chart policy, but not
measured-event training. It does not reproduce the paper's watermark-specific
preparation pools, separate 20k--320k sessions, or full-budget rule counts.
Supplied-rule audit uses dataset test images, not the paper's independent
ball-sampling protocol. The archived tables remain separate historical
measurements.

Actual CIFAR-10 and CelebA images were not used in this validation. CelebA's
partition helper was compared against the original NumPy procedure on
synthetic attribute labels. Identical source-image ordering is required
to recover the original image identities. The full 30-epoch defaults,
CUDA execution, other Python versions, and a fresh dependency installation
were not validated.
