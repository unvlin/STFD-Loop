# STFD-Loop

**Skeleton-based repetitive action counting with parameter-shared temporal refinement and quantization-aware evaluation**

Research on efficient repetition counting from skeleton sequences, including shared-weight temporal modeling, multi-scale motion compensation, lightweight student distillation, and count drift under INT8 quantization.

> **Pre-acceptance release — verified Rev3 snapshot (December 28–29, 2026).** This is a deliberately limited public reproducibility release of 12 teacher and 9 student runs from the preceding Rev3 experiments, not a full implementation of the submitted manuscript. The final Period-STFD-Loop and CDA-PTQ implementations, associated experiment records and model checkpoints are not publicly distributed here. The submitted-work source code, clean split indices and multi-seed logs are available from the corresponding author upon reasonable request. A fuller public release is planned following acceptance, subject to verification and applicable permissions. The original public snapshot remains available at commit `e28e019`.
## Overview

Repetitive action counting (RAC) estimates the number of completed movement cycles from a skeleton sequence. Instead of classifying each frame as a repetition, the counter predicts a temporal density and integrates it over time:

```text
Skeleton sequence -> Motion features -> Temporal encoder -> Density -> Count
                                       |
                             Shared-weight refinement
                                       |
                             Multi-scale motion compensation

                               Teacher
                                 |
                       Density + relation distillation
                                 v
                      Lightweight CNN student
                                 |
                        FP32 ONNX -> INT8 QDQ ONNX
```

The released teacher uses a shared temporal Transformer across refinement steps, gated state fusion, and motion compensation. The student is an attention-free convolutional counter investigated with direct supervision, uniform relation distillation, and density-weighted relation distillation. Static ONNX Runtime quantization is evaluated using counting accuracy and quantization-induced count drift.

## Get started

```bash
git clone https://github.com/unvlin/STFD-Loop.git
cd STFD-Loop
python3 tools/verify_snapshot.py
```

The verification script uses only the Python standard library. It checks the archived SHA-256 manifest, verifies the 12 teacher and 9 student seed/variant pairs, and prints their mean metrics. It does **not** train models, download datasets, or imply that new experiments were run.

| Resource | Purpose |
| --- | --- |
| [Source code](src/) | Model definitions, data utilities, losses and evaluation metrics |
| [Training and quantization](scripts/) | Training, ablations, ONNX export and static QDQ INT8 |
| [Teacher experiments](experiments/neurocomputing_rev3_20261228/) | Corrected teacher training and multi-seed queue |
| [Student experiments](experiments/neurocomputing_rev3_students/) | Seed-matched student training and quantization audits |
| [Results](results/) | Per-run JSON, summary tables, paired comparisons and logs |
| [Splits](splits/) | Frozen row indices, clip IDs and eligibility flags |
| [Environment](environment/) | Recorded package versions |
| [Provenance](provenance/) | Original archive and public-file digests |
| [Reproduction notes](docs/REPRODUCE.md) | Data preparation, original commands and limitations |

## Archived results

All results below refer to **Rev3**, not the final Period-STFD-Loop or CDA-PTQ experiments. The cleaned training set contains 754 eligible clips, validation 130, and test 151. Seeds are 42, 102 and 202.

### Teacher: shared temporal depth and motion compensation

| Variant | Single-view MAE ↓ | TTA MAE ↓ | TTA OBO ↑ |
| --- | ---: | ---: | ---: |
| Shared, 1 step | 0.2073 | 0.2031 | 62.25% |
| Shared, 4 steps | 0.2293 | 0.2213 | 65.56% |
| Shared, 4 steps, no motion compensation | 0.2524 | 0.2452 | 57.17% |
| Unshared, 3 layers, no step embedding | 0.2069 | 0.2062 | 64.24% |

Four-step refinement improves the observed augmented OBO mean, but not MAE; three runs do not establish statistical superiority. The unshared comparison also changes depth and step encoding, so it does not isolate parameter sharing. See [teacher metrics](results/teacher/) and [paired comparisons](results/pairs.csv).

### Student: FP32 and static QDQ INT8

| Training objective | FP32 MAE ↓ | FP32 OBO ↑ | INT8 MAE ↓ | INT8 OBO ↑ | INT8 exact ↑ | Count drift ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 0.2142 | 61.59% | 0.2122 | 61.15% | 27.15% | 0.1144 |
| Uniform KD | 0.2218 | 67.11% | 0.2228 | 67.11% | 27.15% | 0.1590 |
| Density-weighted KD | 0.1985 | 67.11% | 0.1937 | 67.11% | 30.46% | 0.2079 |

Density-weighted KD has the lowest observed INT8 MAE in this comparison, while direct training has the lowest count drift. Both KD variants reach the same pooled OBO. The paired confidence interval for weighted versus uniform KD MAE crosses zero. Refer to [the complete results discussion](results/Rev3_results.md) instead of treating these observations as a significant improvement.

## Reproducibility

- Python 3.10.15, PyTorch 2.6.0, NumPy 2.2.6, ONNX and ONNX Runtime 1.23.2 were recorded in the source environment.
- Obtain RepCount-A and UCFRep data from their original providers and comply with their licenses. No dataset videos, raw annotations, or full skeleton arrays are redistributed here.
- The archived scripts preserve historical paths and settings. See the [reproduction notes](docs/REPRODUCE.md) before running them. Full training on a fresh clone has not been verified.
- Frozen weights and ONNX model exports are not included. Some audit scripts require those archived artifacts.
- Default-thread re-evaluation reproduced the archived metrics within tolerance; an initial strict four-thread audit did not. Both records are retained for transparency.

## Release coverage

| Material | Status |
| --- | --- |
| Rev3 models, training code, splits and records | Available |
| 12 teacher and 9 student runs | Archived |
| Final Period-STFD-Loop and CDA-PTQ implementation and corresponding logs | Pending verified public release |
| Checkpoints and ONNX exports | Not distributed |
| Code license | Pending author selection |

The original ZIP snapshot is preserved at [commit e28e019](https://github.com/unvlin/STFD-Loop/tree/e28e019) for reference and to maintain the manuscript's provenance link. New documentation and verification utilities are separate from the original experimental code.

## License and contact

Public access is not a grant of a particular open-source license; a license will be added after author approval. Dataset and dependency licenses remain applicable. Questions about the reported experiments and additional reproducibility materials can be directed to the corresponding author.
