#!/usr/bin/env python3
"""
Cleanup helper to slim the workspace down to an inference-only runtime.

By default this runs in dry-run mode and lists what would be removed.
Use --apply to actually delete files.

Keeps:
- tools/predict_cli.py
- models/ovr_ensemble_bundle.joblib
- data/formatted_training_data.csv (for batch inference)
- results/ (kept; can be emptied with --clear-results)
- requirements.txt, README.md
- .venv/ (never touched)

Removes (if present):
- data heavy sources: chemBlData/, CT-ADE-main-dataset/, faersData/, pubChemData/,
  SIDER4-master-dataset/, ML Clinical Trials - Galeano and Paccanaro-dataset/, siderData/
  and extra CSVs not required for inference like train.csv, unified_adr_dataset.csv,
  drug_embeddings_data.csv, drugs_side_effects_drugs_com.csv
- models/demo_ensemble/
- catboost_info/
- training and notebook/dev utilities: src/, analyze_datasets.py, demo.py, format_data.py,
  train.py, train_ensemble.py, train_production.py, colab_setup.ipynb
- requirements-dev.txt, setup.py, REFACTORING_SUMMARY.md (optional)

You can override with --keep or --extra PATH to preserve/remove additional items.
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Iterable, List, Tuple

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_KEEP = {
    'tools/predict_cli.py',
    'models/ovr_ensemble_bundle.joblib',
    'data/formatted_training_data.csv',
    'results',
    'requirements.txt',
    'README.md',
}

DEFAULT_REMOVE = [
    # heavy data sources
    'data/chemBlData',
    'data/CT-ADE-main-dataset',
    'data/faersData',
    'data/pubChemData',
    'data/SIDER4-master-dataset',
    'data/ML Clinical Trials - Galeano and Paccanaro-dataset',
    'data/siderData',
    'data/train.csv',
    'data/unified_adr_dataset.csv',
    'data/drug_embeddings_data.csv',
    'data/drugs_side_effects_drugs_com.csv',
    # models/demo and training logs
    'models/demo_ensemble',
    'catboost_info',
    # training code and utilities
    'src',
    'analyze_datasets.py',
    'demo.py',
    'format_data.py',
    'train.py',
    'src/train.py',
    'src/train_ensemble.py',
    'train_production.py',
    'colab_setup.ipynb',
    # dev-only
    'requirements-dev.txt',
    'REFACTORING_SUMMARY.md',
    'setup.py',
]

NEVER_TOUCH = {'.venv'}


def as_rel(p: Path) -> str:
    try:
        return str(p.relative_to(ROOT))
    except Exception:
        return str(p)


def path_size_bytes(p: Path) -> int:
    if not p.exists():
        return 0
    if p.is_file():
        return p.stat().st_size
    total = 0
    for child in p.rglob('*'):
        if child.is_file():
            try:
                total += child.stat().st_size
            except OSError:
                pass
    return total


def collect_targets(remove_list: Iterable[str], keep_set: set, extra_remove: Iterable[str]) -> List[Tuple[Path, int]]:
    targets: List[Tuple[Path, int]] = []
    for rel in list(remove_list) + list(extra_remove):
        rel = rel.strip().strip('"')
        if not rel:
            continue
        p = ROOT / rel
        if not p.exists():
            continue
        top = p
        # safety: skip venv and explicitly kept items
        if any(as_rel(top).split(os.sep)[0] == nt for nt in NEVER_TOUCH):
            continue
        if as_rel(top) in keep_set:
            continue
        sz = path_size_bytes(top)
        targets.append((top, sz))
    # de-dup by path
    seen = set()
    uniq: List[Tuple[Path, int]] = []
    for p, s in sorted(targets, key=lambda x: as_rel(x[0]).lower()):
        if p in seen:
            continue
        seen.add(p)
        uniq.append((p, s))
    return uniq


def format_size(n: int) -> str:
    for unit in ['B','KB','MB','GB','TB']:
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def main():
    ap = argparse.ArgumentParser(description='Slim workspace to inference-only runtime')
    ap.add_argument('--apply', action='store_true', help='Actually delete files/folders')
    ap.add_argument('--keep', action='append', default=[], help='Additional relative paths to keep')
    ap.add_argument('--extra', action='append', default=[], help='Additional relative paths to remove')
    ap.add_argument('--clear-results', action='store_true', help='Clear results/ contents but keep the folder')
    args = ap.parse_args()

    keep = set(DEFAULT_KEEP)
    for k in args.keep:
        keep.add(k)

    targets = collect_targets(DEFAULT_REMOVE, keep, args.extra)

    print(f"Root: {ROOT}")
    print("Mode: DRY-RUN" if not args.apply else "Mode: APPLY")
    if args.clear_results:
        print("Note: results/ will be cleared.")
    print("\nWould remove:")
    total = 0
    for p, s in targets:
        total += s
        print(f"  - {as_rel(p)}  ({format_size(s)})")
    print(f"\nTotal size: {format_size(total)} across {len(targets)} items")

    if not args.apply:
        return

    # Apply deletions
    for p, _ in targets:
        try:
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
            print(f"Deleted: {as_rel(p)}")
        except Exception as e:
            print(f"Failed to delete {as_rel(p)}: {e}")

    # Optionally clear results/
    if args.clear_results:
        res_dir = ROOT / 'results'
        if res_dir.exists() and res_dir.is_dir():
            for child in res_dir.iterdir():
                try:
                    if child.is_dir():
                        shutil.rmtree(child)
                    else:
                        child.unlink()
                except Exception as e:
                    print(f"Failed to remove {as_rel(child)}: {e}")
            print("Cleared: results/")

    print('\nCleanup complete.')


if __name__ == '__main__':
    main()
