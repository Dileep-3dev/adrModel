"""
Safe cleanup utility to remove unwanted caches, temporary files, and intermediates
without touching your datasets, models, or results.

Usage:
    python tools/cleanup_workspace.py --dry-run  # show what would be deleted
    python tools/cleanup_workspace.py            # actually delete
"""
from pathlib import Path
import argparse
import shutil

SAFE_DIRS_TO_KEEP = {"data", "models", "results"}
EXCLUDE_DIRS = {".venv", "venv", ".git", ".vscode", ".idea"}
TARGETS = [
    "**/__pycache__",
    "**/.pytest_cache",
    "**/.ipynb_checkpoints",
    "**/.mypy_cache",
    "**/.cache",
    "**/*.pyc",
    "**/*.pyo",
    "**/*.tmp",
    "**/temp",
    "**/tmp",
    "logs",
]

# Optional groups
TRAINING_LOGS = [
    "catboost_info",
    "evaluation_results",
    "logs",
]

DEMO_ARTIFACTS = [
    "models/demo_ensemble",
]

HEAVY_VENDOR_DATA = [
    "data/CT-ADE-main-dataset",
    "data/SIDER4-master-dataset",
    "data/ML Clinical Trials - Galeano and Paccanaro-dataset",
    "data/pubChemData",
    "data/chemBlData",
    "data/siderData",
    "data/faersData",
]

# Core data files to keep if present
CORE_DATA_KEEP = {
    "data/unified_adr_dataset.csv",
    "data/drugs_side_effects_drugs_com.csv",
    "data/drug_embeddings_data.csv",
    "data/train.csv",
}

def is_under_kept_dir(path: Path) -> bool:
    parts = set(path.parts)
    return bool(parts & SAFE_DIRS_TO_KEEP)

def is_under_excluded_dir(path: Path) -> bool:
    parts = set(path.parts)
    return bool(parts & EXCLUDE_DIRS)

def main():
    ap = argparse.ArgumentParser(description="Safe cleanup utility")
    ap.add_argument("--root", default=".", help="Project root to clean")
    ap.add_argument("--dry-run", action="store_true", help="Only print what would be removed")
    ap.add_argument("--remove-training-logs", action="store_true", help="Remove training logs (catboost_info, evaluation_results, logs)")
    ap.add_argument("--remove-demos", action="store_true", help="Remove demo artifacts (e.g., models/demo_ensemble)")
    ap.add_argument("--remove-vendor-data", action="store_true", help="Remove heavy external datasets under data/")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    to_delete = []

    for pattern in TARGETS:
        for p in root.glob(pattern):
            # Never delete inside data/models/results or excluded directories
            if is_under_kept_dir(p) or is_under_excluded_dir(p):
                continue
            to_delete.append(p)

    if args.remove_training_logs:
        for rel in TRAINING_LOGS:
            p = (root / rel).resolve()
            if p.exists() and not is_under_kept_dir(p):
                to_delete.append(p)

    if args.remove_demos:
        for rel in DEMO_ARTIFACTS:
            p = (root / rel).resolve()
            if p.exists() and not is_under_kept_dir(p) and not is_under_excluded_dir(p):
                to_delete.append(p)

    if args.remove_vendor_data:
        for rel in HEAVY_VENDOR_DATA:
            p = (root / rel).resolve()
            if p.exists():
                # Only remove subfolders of data/, never data/ itself
                if root.joinpath("data").resolve() in p.parents:
                    to_delete.append(p)

    # De-duplicate and sort longer paths first
    uniq = sorted(set(to_delete), key=lambda p: (len(p.parts), str(p)), reverse=True)

    if args.dry_run:
        print("Would remove ({} items):".format(len(uniq)))
        for p in uniq:
            print(" -", p)
        # Also show core data files that are preserved if present
        kept = [str((root / k).resolve()) for k in CORE_DATA_KEEP if (root / k).exists()]
        if kept:
            print("\nWill keep core data files:")
            for k in kept:
                print(" +", k)
        print("\nExcluded directories (never touched):", ", ".join(sorted(EXCLUDE_DIRS)))
        return

    for p in uniq:
        try:
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            elif p.exists():
                p.unlink()
            print("Removed:", p)
        except Exception as e:
            print("Failed to remove:", p, e)

if __name__ == "__main__":
    main()