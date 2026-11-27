"""
Parser for ECFP / descriptor .dat files from Liu_Data / AEOLUS feature sets.
Produces aggregated features per drug identifier (bit_count, average_position, etc.).

Supports plain .dat, .dat.gz, or .zip archives (auto-detects member ending with .dat unless --zip-member provided).

Usage:
    python tools/parse_ecfp_dat.py --dat adr_datasets/RecSys23-ADRnet-main/data/Liu_Data/ECFPFeature.dat --out data/ecfp_features.csv
    python tools/parse_ecfp_dat.py --dat adr_datasets/RecSys23-ADRnet-main/data/Liu_Data/ECFPFeature.dat.gz --out data/ecfp_features.csv
"""
import argparse
import os
import csv
import contextlib
import gzip
import io
import zipfile
from collections import defaultdict


@contextlib.contextmanager
def open_dat_stream(path: str, member_hint: str = None):
    lower = path.lower()
    if lower.endswith('.gz'):
        with gzip.open(path, 'rt', encoding='utf-8', errors='ignore') as fh:
            yield fh
    elif lower.endswith('.zip'):
        with zipfile.ZipFile(path, 'r') as zf:
            names = zf.namelist()
            target = None
            if member_hint and member_hint in names:
                target = member_hint
            else:
                for name in names:
                    if name.lower().endswith('.dat'):
                        target = name
                        break
            if not target:
                raise ValueError(f"No .dat file found inside {path}")
            with zf.open(target, 'r') as raw:
                with io.TextIOWrapper(raw, encoding='utf-8', errors='ignore') as txt:
                    yield txt
    else:
        with open(path, 'r', encoding='utf-8', errors='ignore') as fh:
            yield fh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dat', required=True, help='Path to .dat/.dat.gz/.zip feature file')
    ap.add_argument('--out', required=True, help='Output CSV path')
    ap.add_argument('--limit', type=int, default=None, help='Optional line limit')
    ap.add_argument('--zip-member', help='Specific member name inside .zip archive to read')
    args = ap.parse_args()

    feature_acc = defaultdict(lambda: {
        'count': 0,
        'sum_bitcount': 0,
        'sum_length': 0
    })

    with open_dat_stream(args.dat, args.zip_member) as f:
        for i, line in enumerate(f):
            if args.limit and i >= args.limit:
                break
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            drug_id = parts[0]
            bits = parts[-1]
            bit_count = bits.count('1')
            feature_acc[drug_id]['count'] += 1
            feature_acc[drug_id]['sum_bitcount'] += bit_count
            feature_acc[drug_id]['sum_length'] += len(bits)
            if (i+1) % 500000 == 0:
                print(f"Processed {i+1} lines...")

    rows = []
    for did, agg in feature_acc.items():
        avg_bit_density = agg['sum_bitcount'] / max(agg['sum_length'], 1)
        rows.append([did, agg['count'], agg['sum_bitcount'], agg['sum_length'], avg_bit_density])

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', newline='', encoding='utf-8') as wf:
        w = csv.writer(wf)
        w.writerow(['drug_id', 'record_count', 'total_bitcount', 'total_length', 'avg_bit_density'])
        w.writerows(rows)
    print(f"✓ Saved aggregated ECFP features for {len(rows)} drugs to {args.out}")

if __name__ == '__main__':
    main()
