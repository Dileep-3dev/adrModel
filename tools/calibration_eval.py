import argparse
import json
import os
from typing import Dict, Any

import joblib
import numpy as np
import pandas as pd


def bin_calibration(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> Dict[str, Any]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins) - 1
    bin_ids = np.clip(bin_ids, 0, n_bins - 1)
    acc = np.zeros(n_bins)
    conf = np.zeros(n_bins)
    cnt = np.zeros(n_bins)
    for b in range(n_bins):
        m = bin_ids == b
        if np.any(m):
            acc[b] = np.mean(y_true[m])
            conf[b] = np.mean(y_prob[m])
            cnt[b] = np.sum(m)
        else:
            acc[b] = np.nan
            conf[b] = (bins[b] + bins[b + 1]) / 2.0
            cnt[b] = 0
    valid = cnt > 0
    ece = float(np.sum((cnt[valid] / np.maximum(cnt[valid].sum(), 1.0)) * np.abs(acc[valid] - conf[valid]))) if np.any(valid) else float('nan')
    return {"bins": bins.tolist(), "acc": acc.tolist(), "conf": conf.tolist(), "count": cnt.tolist(), "ece": ece}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=os.path.join("models", "ovr_ensemble_bundle.joblib"))
    ap.add_argument("--csv", required=True, help="CSV with text and label columns")
    ap.add_argument("--text-col", default="drug_name")
    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--out", default=os.path.join("results", "calibration.json"))
    args = ap.parse_args()

    bundle = joblib.load(args.bundle)
    from app import _make_features  # reuse utilities

    v_word, v_char = bundle["vectorizer_word"], bundle["vectorizer_char"]
    label_cols = bundle["label_cols"]

    df = pd.read_csv(args.csv)
    texts = df[args.text_col].astype(str).tolist()
    X = _make_features(texts, v_word, v_char)

    # Predict probabilities
    models: Dict[str, list] = bundle["models"]
    weights: Dict[str, float] = bundle.get("ensemble_weights", {})

    def predict_probs(models_pack, X):
        import xgboost as xgb
        import numpy as np
        from app import _xgb_predict
        probs = []
        for per_models in models_pack:
            if not per_models:
                probs.append(np.zeros(X.shape[0]))
                continue
            first = per_models[0]
            is_lgb = first.__class__.__module__.startswith("lightgbm.")
            if is_lgb:
                fold_ps = [m.predict(X, num_iteration=m.best_iteration) for m in per_models]
            else:
                dX = xgb.DMatrix(X)
                fold_ps = [_xgb_predict(m, dX) for m in per_models]
            probs.append(np.mean(fold_ps, axis=0))
        return np.vstack(probs).T

    P_ens = None
    for name, per in models.items():
        P = predict_probs(per, X)
        w = float(weights.get(name, 1.0 / max(len(models), 1)))
        P_ens = P * w if P_ens is None else P_ens + P * w

    Y = df[label_cols].astype(int).values
    cal = bin_calibration(Y.flatten(), P_ens.flatten(), n_bins=args.bins)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(cal, f, indent=2)
    print(f"Saved calibration to {args.out}")


if __name__ == "__main__":
    main()
