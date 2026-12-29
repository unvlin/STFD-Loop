# STFD-Loop — frozen Rev3 experimental snapshot (2026-12-28/29)

This release contains verified first-party source code and experiment records recovered from the original frozen training archives. It is a historical, partial reproducibility release, not a claim that every experiment in the latest manuscript is reproduced by this package.

Download and extract [STFD-Loop_Rev3_Reproducibility_20261228-29.zip](./STFD-Loop_Rev3_Reproducibility_20261228-29.zip) for the organized source tree and verified records.

## Contents

- `src/`, `scripts/`: original models, losses, data-loading utilities, training and ONNX quantization scripts needed by the archived experiments.
- `experiments/neurocomputing_rev3_20261228/`: corrected teacher training and queue scripts. Four teacher variants × three seeds (42, 102, 202).
- `experiments/neurocomputing_rev3_students/`: original student run script and result-audit utilities. Direct, unweighted KD and weighted periodic KD × three seeds.
- `results/`: 12 teacher and 9 student run records, aggregate metrics, paired comparisons, original run and verification logs. The initial strict four-thread audit failed; default-thread verification passed within the documented tolerance. The continuous count drift is thread-setting dependent.
- `splits/`: CSV row indices and clip identifiers derived from the frozen annotation files; includes an eligibility flag reflecting positive count and archived skeleton availability. Eligible counts: cleaned train 754, original train 757, validation 130, test 151. Raw dataset annotations, full skeleton arrays and videos are not redistributed.
- `environment/`: recorded package versions (not a tested lockfile).
- `provenance/`: SHA-256 digests of the original private archives and files in this public snapshot.

## Reproduction prerequisites and limitations

Acquire the underlying dataset and annotations from their authorized sources. Generate or obtain corresponding skeleton arrays under the dataset's terms. Match the published clip identifiers and original order. The archived scripts retain original paths and execution settings for provenance; adapt the historical absolute paths to your environment before use. Use the recorded Python package versions as a starting point, with PyTorch/CUDA and ONNX Runtime. Start with the corrected teacher entry point, then train the three seed-matched student objectives and evaluate the exported FP32 and QDQ INT8 models. Some audit utilities expect private archived checkpoints and exports, which are not included here. This release was syntax-checked and archive checksums were verified; training has not been rerun on the release package.

The latest manuscript's specific Period-STFD-Loop autocorrelation variant and CDA-PTQ implementation have not yet been independently located and matched to their final reported experiments. This release does not establish their reproducibility. No claim of full manuscript replication is made. The frozen weights, ONNX exports, underlying third-party data and private details are excluded. Additional materials will be released as provenance and authorization permit.

Code usage license has not yet been selected by the authors; public availability is not a grant of a specific open-source license.
