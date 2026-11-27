"""
Streaming parser for FAERS XML adverse event reports.
Extract (drug_name, reaction_term) pairs and count frequencies.
Optimized to handle very large XML files without loading all into memory.

Usage:
  python tools/parse_faers_xml.py --xml-folder adr_datasets/faersData/XML --out data/faers_pairs.csv

Output columns:
  drug_name, reaction_term, count

NOTE: This is a simplified extractor; FAERS schema variations may require adjustments.
"""
import argparse
import os
import xml.etree.ElementTree as ET
from collections import Counter
import csv
import tempfile
import zipfile

# Common tag name guesses (FAERS varies across quarterly releases)
DRUG_TAG_CANDIDATES = ["drugname", "drug_name", "prod_ai", "medicinalproduct"]
REACTION_TAG_CANDIDATES = ["reactionmeddrapt", "pt", "reaction_term"]


def extract_pairs(xml_path: str) -> Counter:
    pairs = Counter()
    # Iterative parse
    try:
        context = ET.iterparse(xml_path, events=("start", "end"))
        _, root = next(context)  # get root
        current_drugs = []
        current_reactions = []
        for event, elem in context:
            tag_lower = elem.tag.lower()
            if event == "end":
                # Capture drug
                if any(tag_lower.endswith(cand) for cand in DRUG_TAG_CANDIDATES):
                    txt = (elem.text or "").strip()
                    if txt:
                        current_drugs.append(txt)
                # Capture reaction
                if any(tag_lower.endswith(cand) for cand in REACTION_TAG_CANDIDATES):
                    txt = (elem.text or "").strip()
                    if txt:
                        current_reactions.append(txt)
                # On case end (heuristic: patient or safetyreport)
                if tag_lower.endswith("patient") or tag_lower.endswith("safetyreport"):
                    # produce combinations
                    for d in set(current_drugs):
                        for r in set(current_reactions):
                            pairs[(d.lower(), r.lower())] += 1
                    current_drugs.clear()
                    current_reactions.clear()
                    root.clear()
        return pairs
    except Exception as e:
        print(f"XML parse failed for {xml_path}: {e}")
        return pairs


def main():
    ap = argparse.ArgumentParser()
    src_group = ap.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--xml-folder", help="Folder containing FAERS XML files")
    src_group.add_argument("--xml-zip", help="Zip archive containing FAERS XML files")
    ap.add_argument("--out", required=True, help="Output CSV path")
    ap.add_argument("--limit", type=int, default=None, help="Optional limit of files to process")
    args = ap.parse_args()

    work_folder = args.xml_folder
    temp_dir = None
    if args.xml_zip:
        if not os.path.exists(args.xml_zip):
            raise FileNotFoundError(f"Zip not found: {args.xml_zip}")
        temp_dir = tempfile.mkdtemp(prefix="faers_xml_")
        print(f"Extracting {args.xml_zip} -> {temp_dir}")
        with zipfile.ZipFile(args.xml_zip, 'r') as zf:
            zf.extractall(temp_dir)
        work_folder = temp_dir

    xml_files = []
    if work_folder and os.path.isdir(work_folder):
        for root, _, files in os.walk(work_folder):
            for f in files:
                if f.lower().endswith('.xml'):
                    xml_files.append(os.path.join(root, f))
    if not xml_files:
        print("No XML files found.")
        return
    if args.limit:
        xml_files = xml_files[:args.limit]
    print(f"Processing {len(xml_files)} XML files...")

    global_counter = Counter()
    for i, xf in enumerate(xml_files, 1):
        print(f"[{i}/{len(xml_files)}] {os.path.basename(xf)}")
        c = extract_pairs(xf)
        global_counter.update(c)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(["drug_name", "reaction_term", "count"])
        for (drug, react), cnt in global_counter.items():
            w.writerow([drug, react, cnt])
    print(f"✓ Saved {len(global_counter)} pairs to {args.out}")

    if temp_dir:
        # Leave extracted files for potential reuse; could clean if desired.
        print(f"Temporary extracted XML retained at: {temp_dir}")


if __name__ == "__main__":
    main()
