# Reproducing the archived Rev3 experiments

This document describes the archived workflow; it is not a verified end-to-end installer. The original source files have not been edited.

## 1. Inspect the snapshot

From the repository root run `python3 tools/verify_snapshot.py`. This does not require PyTorch or a GPU.

## 2. Set up the environment

Use the recorded environment in [package_versions.json](../environment/package_versions.json). The historical machine used Linux with Python 3.10.15, CUDA-enabled PyTorch 2.6.0, and ONNX Runtime 1.23.2. Install PyTorch with the appropriate CUDA build for your GPU; install the analysis/export dependencies in a virtual environment. The environment record is not a portable lockfile.

## 3. Prepare authorized data

Acquire RepCount-A from its original provider. Use its original annotation CSVs and matching skeleton arrays with shape `[frames, joints, channels]`. Read [the archived dataset implementation](../scripts/train_stfd_sota.py) for its expected annotation columns and filename conventions. Skeleton extraction requires OpenCV, Ultralytics and appropriate pose weights; no third-party weights are distributed.

The CSVs under `splits/` contain only row indices, clip identifiers and eligibility, not the complete training annotations. Match row indices to the correct original annotation file and verify clip IDs before reconstructing the clean annotation CSV. Do not substitute these index files directly for the annotation CSVs. Retain positive-count eligibility and data availability checks. The recorded clean train/validation/test counts are 754/130/151 eligible videos; original train is 757.

## 4. Teacher and student workflow

The original corrected teacher script uses a historical absolute repository path and output directory. Adjust these paths for your system, retain the original data layout under `data/skeletons/`, and place your reconstructed `train_clean.csv` where the teacher script expects it.

The original queue invocation (after configuring the paths and data) is:

```bash
PYTHONPATH=. python experiments/neurocomputing_rev3_20261228/run_queue.py \
  STFDLoop_L1 Full_L4 Unshared_NoStep_L3 NoMotion_L4
```

This trains four teacher variants for seeds 42, 102, 202. The queue refuses to overwrite existing checkpoints/results. Do not run on the frozen archive directory; use a separate output location.

The archived student launcher expects `train_clean.csv` and `clean_retrain/` (including seed-matched Full_L4 teacher checkpoints) at its historical base directory. Adapt its base/output paths and ensure the necessary directories exist before execution. It requires a CUDA GPU even for the Direct objective because the original runner loads the teacher for every regime.

```bash
PYTHONPATH=. python experiments/neurocomputing_rev3_students/run.py 0 1 2 3 4 5 6 7 8
```

IDs 0–2 use seed 42; 3–5 use seed 102; 6–8 use seed 202. Within each group the order is Direct, Unweighted_KD, Weighted_Periodic_KD. The script trains, exports FP32 ONNX, applies static QDQ INT8 quantization with 32 calibration clips, and evaluates the matching test split. The archived results are not modified when reading the repository; configure an output directory before running.

## 5. Verification boundaries

The public snapshot excludes raw data, teacher/student weights and ONNX exports. The audit scripts in the student folder were written for the original archive and expect those files. Archived logs demonstrate the earlier checks, including the initial failed strict four-thread audit. No new training or full reproduction is claimed by the documentation or the verification utility. The final manuscript's Period-STFD-Loop and CDA-PTQ implementations/results remain outside this verified snapshot.
