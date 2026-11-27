r"""
CLI for local inference using the saved OVR ensemble.

Usage examples (PowerShell):
  # Single texts
  python tools/predict_cli.py --text "aspirin" "metformin 500 mg"

  # Batch from CSV
  python tools/predict_cli.py --csv d:\ADRs\data\formatted_training_data.csv --text-col drug_name --out d:\ADRs\results\predictions.csv

Options:
  --bundle   Path to the saved ensemble (default: models/ovr_ensemble_bundle.joblib)
  --top-k    How many top ADRs to display/save per row (default: 5)
  --text     One or more input texts
  --csv      Path to an input CSV file
  --text-col Column name in the CSV that contains the text
  --out      Optional CSV path to write predictions for CSV mode
"""

from __future__ import annotations

import argparse
import os
from typing import List, Dict, Any, Tuple
import warnings
import difflib

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix

# Silence harmless warnings:
try:
    from sklearn.exceptions import InconsistentVersionWarning
    warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
except Exception:
    pass
# XGBoost CPU fallback messages (when no CUDA/GPU present)
warnings.filterwarnings("ignore", message=r".*No visible GPU is found.*")
warnings.filterwarnings("ignore", message=r".*XGBoost is not compiled with CUDA support.*")
warnings.filterwarnings("ignore", message=r".*Changing updater from `grow_gpu_hist` to `grow_quantile_histmaker`.*")


def _xgb_predict(m, dmat):
    """XGBoost 2.x-safe prediction using best_iteration if available."""
    try:
        import xgboost as xgb  # noqa: F401
    except Exception:
        raise RuntimeError("xgboost not installed. Please `pip install xgboost`. ")
    bi = getattr(m, "best_iteration", None)
    return m.predict(dmat) if bi is None else m.predict(dmat, iteration_range=(0, int(bi) + 1))


def _predict_probs(models_pack: List[list], X) -> np.ndarray:
    """Average probabilities across folds for each label.
    models_pack: list of per-label lists; each inner list contains fold models for that label.
    X: sparse matrix of features for N samples.
    """
    try:
        import lightgbm as lgb  # noqa: F401
        import xgboost as xgb
    except Exception:
        # We still try, but calls will fail later with clearer error
        pass

    probs = []
    for per_models in models_pack:
        if not per_models:
            probs.append(np.zeros(X.shape[0]))
            continue
        first = per_models[0]
        # LightGBM booster identification (duck-typing)
        is_lgb = first.__class__.__module__.startswith("lightgbm.")
        if is_lgb:
            fold_ps = [m.predict(X, num_iteration=m.best_iteration) for m in per_models]
        else:
            import xgboost as xgb
            dX = xgb.DMatrix(X)
            fold_ps = [_xgb_predict(m, dX) for m in per_models]
        probs.append(np.mean(fold_ps, axis=0))
    return np.vstack(probs).T  # (N, L)


def _make_features(texts: List[str], v_word, v_char):
    texts = ["" if t is None else str(t) for t in texts]
    Xw = v_word.transform(texts)
    Xc = v_char.transform(texts)
    Xn = csr_matrix(np.c_[list(map(len, texts)), [len(s.split()) for s in texts]])
    return hstack([Xw, Xc, Xn]).tocsr()


def predict_texts(bundle: Dict[str, Any], texts: List[str], top_k: int = 5):
    v_word, v_char = bundle["vectorizer_word"], bundle["vectorizer_char"]
    label_cols = bundle["label_cols"]
    models: Dict[str, list] = bundle["models"]
    weights: Dict[str, float] = bundle.get("ensemble_weights", {})
    ens_thr = np.array(bundle.get("ensemble_thresholds", [0.5] * len(label_cols)))

    X = _make_features(texts, v_word, v_char)

    P_ens = None
    for name, per in models.items():
        P = _predict_probs(per, X)
        w = float(weights.get(name, 1.0 / max(len(models), 1)))
        P_ens = P * w if P_ens is None else P_ens + P * w

    preds = (P_ens >= ens_thr).astype(int)
    nice_labels = [c.replace("label_", "") for c in label_cols]
    outputs = []
    for i, txt in enumerate(texts):
        top_idx = np.argsort(P_ens[i])[-top_k:][::-1]
        outputs.append({
            "text": txt,
            "positives": [nice_labels[j] for j in np.where(preds[i] == 1)[0]],
            "top_k": [(nice_labels[j], float(P_ens[i, j]), float(ens_thr[j])) for j in top_idx],
        })
    return outputs


def main():
    ap = argparse.ArgumentParser(description="OVR ensemble inference CLI")
    ap.add_argument("--bundle", default=os.path.join("models", "ovr_ensemble_bundle.joblib"), help="Path to joblib bundle")
    ap.add_argument("--top-k", type=int, default=5, help="Top-K ADRs to show")
    ap.add_argument("--text", nargs="*", help="One or more input texts")
    ap.add_argument("--csv", help="Input CSV for batch inference")
    ap.add_argument("--text-col", help="Text column in CSV (required if --csv)")
    ap.add_argument("--out", help="Optional output CSV path for batch mode")
    ap.add_argument("--restrict-trained", action="store_true", help="Only predict for drugs seen in training (exact match on canonical form)")
    ap.add_argument("--trained-csv", default=os.path.join("results", "trained_drugs.csv"), help="Path to trained drug list CSV (fallback to data/formatted_training_data.csv if missing)")
    args = ap.parse_args()

    if not os.path.exists(args.bundle):
        raise SystemExit(f"Bundle not found: {args.bundle}")
    bundle = joblib.load(args.bundle)

    def canonicalize(s: str) -> str:
        return " ".join(str(s).strip().split()).lower() if s is not None else ""

    def load_trained_set(path_csv: str) -> Tuple[set, Dict[str, str]]:
        can_set = set()
        can2rep: Dict[str, str] = {}
        if os.path.exists(path_csv):
            try:
                df_td = pd.read_csv(path_csv)
                if {"drug_name_canonical", "drug_name"}.issubset(df_td.columns):
                    for _, r in df_td.iterrows():
                        c = str(r["drug_name_canonical"]) if pd.notna(r["drug_name_canonical"]) else ""
                        d = str(r["drug_name"]) if pd.notna(r["drug_name"]) else ""
                        if c:
                            can_set.add(c)
                            if c not in can2rep:
                                can2rep[c] = d
                    return can_set, can2rep
            except Exception:
                pass
        # Fallback: build from formatted_training_data.csv
        fallback = os.path.join("data", "formatted_training_data.csv")
        if os.path.exists(fallback):
            df_tr = pd.read_csv(fallback)
            col = args.text_col or "drug_name"
            if col in df_tr.columns:
                for v in df_tr[col].astype(str).fillna(""):
                    c = canonicalize(v)
                    if c:
                        if c not in can2rep:
                            can2rep[c] = v
                        can_set.add(c)
        return can_set, can2rep

    if args.csv:
        if not args.text_col:
            raise SystemExit("--text-col is required when using --csv")
        df = pd.read_csv(args.csv)
        if args.text_col not in df.columns:
            raise SystemExit(f"Column not found in CSV: {args.text_col}")
        texts_all = df[args.text_col].astype(str).tolist()
        if args.restrict_trained:
            can_set, can2rep = load_trained_set(args.trained_csv)
            mask_known = [canonicalize(t) in can_set for t in texts_all]
            unknown_count = mask_known.count(False)
            if unknown_count:
                print(f"Skipping {unknown_count} rows not found in trained drug list.")
        else:
            mask_known = [True] * len(texts_all)
        texts = [t for t, keep in zip(texts_all, mask_known) if keep]
        res = predict_texts(bundle, texts, top_k=args.top_k)
        rows = []
        it = iter(res)
        for t, keep in zip(texts_all, mask_known):
            if keep:
                r = next(it)
                rows.append({
                    "text": r["text"],
                    "positives": "; ".join(r["positives"]),
                    "top_labels": "; ".join(f"{l}:{p:.3f}" for l, p, _ in r["top_k"]),
                    "status": "ok",
                })
            else:
                # provide a suggestion
                sugg = ""
                try:
                    cand = list((load_trained_set(args.trained_csv)[1]).values())
                    m = difflib.get_close_matches(t, cand, n=1, cutoff=0.6)
                    sugg = m[0] if m else ""
                except Exception:
                    pass
                rows.append({
                    "text": t,
                    "positives": "",
                    "top_labels": "",
                    "status": f"unknown{(' -> ' + sugg) if sugg else ''}",
                })
        out_df = pd.DataFrame(rows)
        if args.out:
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            out_df.to_csv(args.out, index=False)
            print("Saved:", args.out)
        else:
            print(out_df.head(20).to_string(index=False))
        return

    # Text mode
    texts = args.text or []
    if not texts:
        raise SystemExit("Provide --text inputs or use --csv mode.")
    if args.restrict_trained:
        can_set, can2rep = load_trained_set(args.trained_csv)
        mask_known = [canonicalize(t) in can_set for t in texts]
    else:
        mask_known = [True] * len(texts)
    known_texts = [t for t, keep in zip(texts, mask_known) if keep]
    res = predict_texts(bundle, known_texts, top_k=args.top_k)
    it = iter(res)
    for t, keep in zip(texts, mask_known):
        if keep:
            r = next(it)
            print("Text:", r["text"]) 
            print("Positives:", ", ".join(r["positives"]))
            print("Top:", ", ".join(f"{l}:{p:.3f}" for l, p, _ in r["top_k"]))
            print("---")
        else:
            cand = []
            try:
                cand = list((load_trained_set(args.trained_csv)[1]).values())
            except Exception:
                pass
            m = difflib.get_close_matches(t, cand, n=3, cutoff=0.6)
            print("Text:", t)
            print("Status: unknown drug. Suggestions:", "; ".join(m) if m else "(none)")
            print("---")


if __name__ == "__main__":
    main()
