"""Check the frozen archive and summarize reported results (stdlib only)."""
import hashlib
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
SEEDS = {42, 102, 202}
TEACHERS = {"Full_L4", "STFDLoop_L1", "Unshared_NoStep_L3", "NoMotion_L4"}
STUDENTS = {"Direct", "Unweighted_KD", "Weighted_Periodic_KD"}


def verify_manifest():
    manifest = ROOT / "provenance/public_files_sha256.txt"
    entries = manifest.read_text().splitlines()
    for entry in entries:
        digest, name = entry.split(maxsplit=1)
        name = name.strip()
        if name == "README.md":
            name = "provenance/archive_README.md"
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Checksum mismatch or missing file: {name}")
    print(f"Verified {len(entries)} archived file checksums.")


def summarize(folder, key, expected, metrics):
    records = [json.loads(p.read_text()) for p in sorted((ROOT / folder).glob("*.json"))
               if p.name != "INDEX.json"]
    pairs = [(r[key], r["seed"]) for r in records]
    wanted = {(v, s) for v in expected for s in SEEDS}
    if len(pairs) != len(wanted) or set(pairs) != wanted:
        raise SystemExit(f"Unexpected or duplicate run records in {folder}: {pairs}")
    print(f"\n{folder}: {len(records)} archived runs")
    print(f"{key:24s} " + " ".join(f"{m:>15s}" for m in metrics))
    for variant in sorted(expected):
        group = [r for r in records if r[key] == variant]
        print(f"{variant:24s} " + " ".join(f"{mean(r[m] for r in group):15.4f}" for m in metrics))


if __name__ == "__main__":
    verify_manifest()
    summarize("results/teacher", "variant", TEACHERS,
              ["single_MAE", "single_OBO", "tta_MAE", "tta_OBO"])
    summarize("results/student", "regime", STUDENTS,
              ["FP32_MAE", "FP32_OBO", "INT8_MAE", "INT8_OBO", "E_N_cont"])
    print("\nArchived results verified; no models were trained or evaluated by this script.")
