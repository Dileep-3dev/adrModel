#!/usr/bin/env python3
"""
List drugs used for training from the formatted training CSV.

Outputs results/trained_drugs.csv with columns:
- drug_name: representative original-cased name
- drug_name_canonical: lowercased/stripped form used to deduplicate
- count: frequency in the dataset

Usage:
  python tools/list_trained_drugs.py \
    --csv data/formatted_training_data.csv \
    --text-col drug_name \
    --out results/trained_drugs.csv
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter, defaultdict
from typing import Dict

import pandas as pd


def canonicalize(s: str) -> str:
    if s is None:
        return ""
    return " ".join(str(s).strip().split()).lower()


def main():
    ap = argparse.ArgumentParser(description="Extract unique drugs from training CSV")
    ap.add_argument("--csv", default=os.path.join("data", "formatted_training_data.csv"))
    ap.add_argument("--text-col", default="drug_name", help="Column containing drug names")
    ap.add_argument("--out", default=os.path.join("results", "trained_drugs.csv"))
    args = ap.parse_args()

    if not os.path.exists(args.csv):
        print(f"CSV not found: {args.csv}", file=sys.stderr)
        sys.exit(1)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    df = pd.read_csv(args.csv)
    if args.text_col not in df.columns:
        print(f"Column '{args.text_col}' not found. Available: {list(df.columns)}", file=sys.stderr)
        sys.exit(2)

    names = df[args.text_col].astype(str).fillna("").tolist()
    can_counts: Counter[str] = Counter()
    can_examples: Dict[str, Counter[str]] = defaultdict(Counter)

    for n in names:
        c = canonicalize(n)
        if not c:
            continue
        can_counts[c] += 1
        can_examples[c][n] += 1

    records = []
    for c, cnt in can_counts.most_common():
        # pick most common original-cased representation as representative
        rep, _ = can_examples[c].most_common(1)[0]
        records.append({
            "drug_name": rep,
            "drug_name_canonical": c,
            "count": cnt,
        })

    out_df = pd.DataFrame(records)
    out_df.to_csv(args.out, index=False)

    print(f"Unique drugs: {len(out_df)}")
    print(f"Saved: {args.out}")
    # print a small preview
    with pd.option_context('display.max_rows', 20, 'display.max_columns', 3):
        print(out_df.head(20))


if __name__ == "__main__":
    main()
