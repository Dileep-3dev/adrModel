"""
Build a unified master training dataset combining multiple heterogeneous ADR sources.

Sources integrated (if present):
    - formatted_training_data.csv (base labeled set) OR path via --base
    - unified_adr_dataset.csv (extra labeled entries) via --unified
    - drugs_side_effects_drugs_com.csv via --drugs-side-effects
    - SIDER: side-effects.tsv (minimal subset)
    - AEOLUS_FinalDrugADR.tsv
    - Clinical trial supplementary datasets (1-6 txt) drug/ADR pairs (heuristic parsing)
    - FAERS pairs CSV(s) via repeated --faers arguments (drug_name, reaction_term, count)
    - chembl_fingerprint_summary.csv via --chembl-fp
    - ecfp_features.csv via --ecfp
    - Optional drug mapping CSV via --mapping with columns: drug_name, chembl_id, drug_id

Output: data/master_train.csv (or custom --out) with columns:
    drug_name, label_<adr_label>..., source_* flags, fingerprint_bitcount?, ecfp_avg_density?

For unlabeled sources (e.g., FAERS pairs, SIDER raw), we map reaction terms to existing label set if exact match after canonicalization; otherwise ignored.

Example:
    python tools/build_master_dataset.py \
        --base data/formatted_training_data.csv \
        --unified adr_datasets/unified_adr_dataset.csv \
        --drugs-side-effects adr_datasets/drugs_side_effects_drugs_com.csv \
        --faers data/faers_pairs_q1.csv --faers data/faers_pairs_q2.csv \
        --chembl-fp data/chembl_fingerprint_summary.csv \
        --ecfp data/ecfp_features.csv \
        --mapping data/drug_id_mapping.csv \
        --clinical-supp-dir "adr_datasets/ML Clinical Trials - Galeano and Paccanaro-dataset" \
        --out data/master_train.csv
"""
import os
import re
import argparse
import pandas as pd
from collections import defaultdict

CANON_PATTERN = re.compile(r"[^a-z0-9]+")


def canonicalize(s: str) -> str:
    return CANON_PATTERN.sub(" ", (s or "").lower()).strip()


def load_if_exists(path: str, **kwargs):
    if os.path.exists(path):
        try:
            if path.endswith('.tsv') or path.endswith('.tsv.gz'):
                return pd.read_csv(path, sep='\t', **kwargs)
            elif path.endswith('.csv'):
                return pd.read_csv(path, **kwargs)
            elif path.endswith('.txt'):
                return pd.read_csv(path, sep='\t', header=None, names=['raw'], **kwargs)
            else:
                return None
        except Exception as e:
            print(f"Failed to load {path}: {e}")
            return None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='data/formatted_training_data.csv', help='Path to base labeled dataset')
    ap.add_argument('--unified', help='Path to unified_adr_dataset.csv')
    ap.add_argument('--drugs-side-effects', help='Path to drugs_side_effects_drugs_com.csv')
    ap.add_argument('--faers', action='append', default=[], help='FAERS pairs CSV (repeatable)')
    ap.add_argument('--chembl-fp', help='Path to chembl_fingerprint_summary.csv')
    ap.add_argument('--ecfp', help='Path to ecfp_features.csv')
    ap.add_argument('--mapping', help='Drug mapping CSV (drug_name, chembl_id, drug_id)')
    ap.add_argument('--clinical-supp-dir', help='Directory with Supplementary Dataset *.txt')
    ap.add_argument('--out', required=True, help='Output CSV path')
    args = ap.parse_args()

    # Base labeled data
    base_df = load_if_exists(args.base)
    if base_df is None:
        raise FileNotFoundError(f"Missing base dataset {args.base}")
    label_cols = [c for c in base_df.columns if c.startswith('label_')]
    print(f"Loaded base dataset: {len(base_df)} rows, {len(label_cols)} labels")

    # Start master with base
    master = base_df.copy()
    master['source_base'] = 1

    # Unified dataset
    uni = load_if_exists(args.unified) if args.unified else None
    if uni is not None:
        # Align columns
        uni_cols = [c for c in uni.columns if c in master.columns]
        uni_sub = uni[uni_cols].copy()
        for lc in label_cols:
            if lc not in uni_sub:
                uni_sub[lc] = 0
        uni_sub['source_unified'] = 1
        master = pd.concat([master, uni_sub], ignore_index=True)
        print(f"Added unified dataset rows: {len(uni_sub)}")

    # Drugs.com side-effects
    drugs_side = load_if_exists(args.drugs_side_effects) if args.drugs_side_effects else None
    if drugs_side is not None and 'drug_name' in drugs_side.columns and 'side_effect' in drugs_side.columns:
        side_rows = []
        for _, r in drugs_side.iterrows():
            dn = r['drug_name']
            se = r['side_effect']
            row = {'drug_name': dn}
            for lc in label_cols:
                row[lc] = int(canonicalize(se) == canonicalize(lc.replace('label_', '')))
            side_rows.append(row)
        se_df = pd.DataFrame(side_rows)
        se_df['source_drugs_com'] = 1
        master = pd.concat([master, se_df], ignore_index=True)
        print(f"Added Drugs.com side-effect derived rows: {len(se_df)}")

    # SIDER side-effects.tsv (optional fixed path if present)
    sider_se = load_if_exists('adr_datasets/SIDER4-master-dataset/data/side-effects.tsv')
    if sider_se is not None and {'drug', 'side_effect'}.issubset(sider_se.columns):
        rows = []
        for _, r in sider_se.iterrows():
            dn = r['drug']
            se = r['side_effect']
            row = {'drug_name': dn}
            for lc in label_cols:
                row[lc] = int(canonicalize(se) == canonicalize(lc.replace('label_', '')))
            rows.append(row)
        sd_df = pd.DataFrame(rows)
        sd_df['source_sider'] = 1
        master = pd.concat([master, sd_df], ignore_index=True)
        print(f"Added SIDER rows: {len(sd_df)}")

    # AEOLUS_FinalDrugADR.tsv (optional fixed path)
    aeol = load_if_exists('adr_datasets/RecSys23-ADRnet-main/data/AEOLUS_Data/AEOLUS_FinalDrugADR.tsv')
    if aeol is not None and {'drug', 'adr'}.issubset(aeol.columns):
        rows = []
        for _, r in aeol.iterrows():
            dn = r['drug']
            adr = r['adr']
            row = {'drug_name': dn}
            for lc in label_cols:
                row[lc] = int(canonicalize(adr) == canonicalize(lc.replace('label_', '')))
            rows.append(row)
        ae_df = pd.DataFrame(rows)
        ae_df['source_aeolus'] = 1
        master = pd.concat([master, ae_df], ignore_index=True)
        print(f"Added AEOLUS rows: {len(ae_df)}")

    # Clinical trial supplementary (heuristic: lines contain drug ADR pairs using ' - ')
    supp_dir = args.clinical_supp_dir or 'adr_datasets/ML Clinical Trials - Galeano and Paccanaro-dataset'
    supp_rows = []
    if os.path.isdir(supp_dir):
        for i in range(1, 7):
            p = os.path.join(supp_dir, f'Supplementary Dataset {i}.txt')
            if not os.path.exists(p):
                continue
            with open(p, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    line = line.strip()
                    if not line or ' - ' not in line:
                        continue
                    drug_part, adr_part = line.split(' - ', 1)
                    row = {'drug_name': drug_part}
                    for lc in label_cols:
                        row[lc] = int(canonicalize(adr_part) == canonicalize(lc.replace('label_', '')))
                    supp_rows.append(row)
        if supp_rows:
            ct_df = pd.DataFrame(supp_rows)
            ct_df['source_clinical_trials'] = 1
            master = pd.concat([master, ct_df], ignore_index=True)
            print(f"Added clinical trial rows: {len(ct_df)}")

    # FAERS pairs (from parse_faers_xml) can be multiple CSVs
    total_faers_rows = 0
    for fp in args.faers:
        faers_pairs = load_if_exists(fp)
        if faers_pairs is None or not {'drug_name','reaction_term'}.issubset(faers_pairs.columns):
            print(f"Skipping FAERS file (missing columns): {fp}")
            continue
        rows = []
        for _, r in faers_pairs.iterrows():
            dn = r['drug_name']
            react = r['reaction_term']
            row = {'drug_name': dn}
            for lc in label_cols:
                row[lc] = int(canonicalize(react) == canonicalize(lc.replace('label_', '')))
            rows.append(row)
        if rows:
            fa_df = pd.DataFrame(rows)
            fa_df['source_faers'] = 1
            master = pd.concat([master, fa_df], ignore_index=True)
            total_faers_rows += len(fa_df)
    if total_faers_rows:
        print(f"Added FAERS rows (aggregate): {total_faers_rows}")

    # Optional mapping file
    mapping_df = load_if_exists(args.mapping) if args.mapping else None
    if mapping_df is not None:
        # Canonicalize for robust merges
        for col in ['drug_name','chembl_id','drug_id']:
            if col in mapping_df.columns:
                mapping_df[col] = mapping_df[col].astype(str)
        mapping_df['drug_name_canon'] = mapping_df['drug_name'].apply(canonicalize)
        master['drug_name_canon'] = master['drug_name'].apply(canonicalize)

    # ChEMBL fingerprints summary (per-drug join if mapping provided)
    chembl_fp = load_if_exists(args.chembl_fp) if args.chembl_fp else None
    if chembl_fp is not None and 'chembl_id' in chembl_fp.columns:
        chembl_fp = chembl_fp.rename(columns={'bit_count': 'fingerprint_bitcount'})
        chembl_fp['chembl_id'] = chembl_fp['chembl_id'].astype(str)
        if mapping_df is not None and 'chembl_id' in mapping_df.columns:
            merged_fp = mapping_df.merge(chembl_fp, on='chembl_id', how='left')
            # merge into master on canonical drug name
            master = master.merge(merged_fp[['drug_name_canon','fingerprint_bitcount']], on='drug_name_canon', how='left')
            print("Integrated ChEMBL fingerprint via mapping.")
        else:
            avg_bit = chembl_fp['fingerprint_bitcount'].mean()
            master['fingerprint_bitcount'] = avg_bit
            print("Integrated ChEMBL fingerprint average (no mapping).")

    # ECFP features (per-drug join if mapping provided)
    ecfp_feat = load_if_exists(args.ecfp) if args.ecfp else None
    if ecfp_feat is not None and {'avg_bit_density','drug_id'}.issubset(ecfp_feat.columns):
        ecfp_feat['drug_id'] = ecfp_feat['drug_id'].astype(str)
        if mapping_df is not None and 'drug_id' in mapping_df.columns:
            merged_ecfp = mapping_df.merge(ecfp_feat[['drug_id','avg_bit_density']], on='drug_id', how='left')
            master = master.merge(merged_ecfp[['drug_name_canon','avg_bit_density']], on='drug_name_canon', how='left')
            master = master.rename(columns={'avg_bit_density':'ecfp_avg_density'})
            print("Integrated ECFP avg density via mapping.")
        else:
            avg_density = ecfp_feat['avg_bit_density'].mean()
            master['ecfp_avg_density'] = avg_density
            print("Integrated ECFP average density (no mapping).")

    # Fill missing auxiliary columns
    aux_cols = [c for c in master.columns if c.startswith('source_')]
    for ac in aux_cols:
        master[ac] = master[ac].fillna(0).astype(int)

    # Deduplicate
    before = len(master)
    drop_cols = [c for c in ['drug_name_canon'] if c in master.columns]
    master = master.drop_duplicates(subset=['drug_name'] + drop_cols)
    print(f"Deduplicated rows: {before} -> {len(master)}")

    # Clean helper columns
    if 'drug_name_canon' in master.columns:
        master.drop(columns=['drug_name_canon'], inplace=True)
    
    # Save
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    master.to_csv(args.out, index=False)
    print(f"✓ Saved master dataset to {args.out} ({len(master)} rows)")

if __name__ == '__main__':
    main()