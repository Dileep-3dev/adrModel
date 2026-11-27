"""
Parser for ChEMBL .fps fingerprint file (e.g., chembl_35.fps or chembl_35.fps.gz).
Produces a CSV with: chembl_id, bit_count, fingerprint_bits (optional truncated string).

The .fps format lines typically: <hex or bitstring> <TAB> <identifier>
We compute bit_count (# of '1's) as simple feature; full bitstring omitted for size unless --keep-bits.

Usage:
    python tools/parse_chembl_fps.py --fps adr_datasets/chemBlData/chembl_35.fps --out data/chembl_fingerprint_summary.csv
    python tools/parse_chembl_fps.py --fps adr_datasets/chemBlData/chembl_35.fps.gz --out data/chembl_fingerprint_summary.csv
"""
import argparse
import os
import csv
import contextlib
import gzip
import io
import zipfile

def parse_fps_line(line: str):
    # Skip header/comment lines
    if line.startswith('#'):
        return None, None, None
    # Expect: <fingerprint>\t<chembl_id> or just metadata
    parts = line.strip().split('\t')
    if len(parts) < 2:
        return None, None, None
    fp, cid = parts[0], parts[1]
    # Determine if hex or bitstring; if hex -> convert to bits length
    if all(c in '0123456789abcdefABCDEF' for c in fp):
        # treat as hex -> convert to binary string
        try:
            bits = bin(int(fp, 16))[2:]
        except Exception:
            bits = ''
    else:
        bits = fp
    bit_count = bits.count('1')
    return cid, bit_count, bits

@contextlib.contextmanager
def open_text_stream(path: str, suffix: str, member_hint: str = None):
    lower = path.lower()
    if lower.endswith('.gz'):
        with gzip.open(path, 'rt', encoding='utf-8', errors='ignore') as fh:
            yield fh
    elif lower.endswith('.zip'):
        with zipfile.ZipFile(path, 'r') as zf:
            candidates = zf.namelist()
            target = None
            if member_hint and member_hint in candidates:
                target = member_hint
            else:
                for name in candidates:
                    if name.lower().endswith(suffix):
                        target = name
                        break
            if not target:
                raise ValueError(f"No member ending with {suffix} found in {path}")
            with zf.open(target, 'r') as raw:
                with io.TextIOWrapper(raw, encoding='utf-8', errors='ignore') as txt:
                    yield txt
    else:
        with open(path, 'r', encoding='utf-8', errors='ignore') as fh:
            yield fh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fps', required=True, help='Path to .fps/.fps.gz/.zip file')
    ap.add_argument('--out', required=True, help='Output CSV')
    ap.add_argument('--limit', type=int, default=None, help='Optional limit for testing')
    ap.add_argument('--keep-bits', action='store_true', help='Store full fingerprint bits (large)')
    ap.add_argument('--zip-member', help='Specific member name inside .zip archive to read')
    args = ap.parse_args()

    rows = []
    with open_text_stream(args.fps, '.fps', args.zip_member) as f:
        for i, line in enumerate(f):
            if args.limit and i >= args.limit:
                break
            cid, bit_count, bits = parse_fps_line(line)
            if not cid:
                continue
            if args.keep_bits:
                rows.append([cid, bit_count, bits])
            else:
                rows.append([cid, bit_count])
            if (i+1) % 500000 == 0:
                print(f"Processed {i+1} lines...")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', newline='', encoding='utf-8') as wf:
        w = csv.writer(wf)
        if args.keep_bits:
            w.writerow(['chembl_id', 'bit_count', 'fingerprint_bits'])
        else:
            w.writerow(['chembl_id', 'bit_count'])
        w.writerows(rows)
    print(f"✓ Saved {len(rows)} fingerprint summaries to {args.out}")

if __name__ == '__main__':
    main()
