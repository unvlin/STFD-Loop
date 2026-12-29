# STFD-Loop | Rev3 results draft

## Effect of recurrent depth and motion compensation
Across three matched training seeds (42, 102, and 202), the four-step model had a higher single-view normalized MAE than the one-step model in every run (mean 0.2293 vs. 0.2073). Under test-time augmentation, the four-step model achieved a higher mean off-by-one accuracy (65.56% vs. 62.25%), while its MAE remained higher (0.2213 vs. 0.2031). Removing motion compensation reduced the mean augmented OBO from 65.56% to 57.17%. The three-layer unshared baseline also changes depth and step encoding, so this comparison cannot isolate the effect of weight sharing.

## Student performance under static quantization
We compared three training objectives using the same cleaned training split (754 samples), validation split (130), test split (151), and 32 calibration clips. Both distillation variants used the corresponding seed-matched frozen four-step teacher. Both retained the output-density loss and differed in the weighting of the temporal relation loss. Each selected student checkpoint was exported to FP32 and QDQ INT8.

| Objective | FP32 MAE | FP32 OBO | INT8 MAE | INT8 OBO | INT8 Exact | Mean absolute count drift |
|---|---:|---:|---:|---:|---:|---:|
| Direct | 0.2142 | 61.59% | 0.2122 | 61.15% | 27.15% | 0.1144 |
| Uniform KD | 0.2218 | 67.11% | 0.2228 | 67.11% | 27.15% | 0.1590 |
| Weighted KD | 0.1985 | 67.11% | 0.1937 | 67.11% | 30.46% | 0.2079 |

Both distilled models achieved the same INT8 OBO (304/453 seed-clip evaluations). Weighted KD yielded 138 exact counts versus 123 for uniform KD, alongside larger absolute quantization drift. The paired INT8 MAE difference (weighted minus uniform) was -0.0291 (exploratory 95% t interval, -0.1112 to 0.0530). The same 151 clips were evaluated for each of three seeds, so the 453 observations are not independent.

## Verification and follow-up
Re-evaluation under the default thread setting reproduced the reported metrics within tolerance. Four-thread inference produced small continuous differences but no rounded count changes across 18 exports. Retain the initial strict audit log for traceability.

Next compare an untied four-step teacher with identical step encoding and gates, and a parameter-matched single-scale motion control. Separate density-only and weighted relation-only losses. Use the same seeds, validation selection and fixed test protocol. Benchmark the archived exports directly for latency and size.
