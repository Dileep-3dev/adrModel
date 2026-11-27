"""Headless comparison of two ensemble bundles.
Computes Brier Score, Expected Calibration Error (ECE), and McNemar's test per label.

Usage:
  python tools/evaluate_bundle.py \
    --bundle-a models/ovr_ensemble_bundle.joblib \
    --bundle-b models/ovr_ensemble_bundle_new.joblib \
    --data data/master_train.csv \
    --out models/comparison_metrics.json
"""
import argparse
import json
import joblib
import numpy as np
import pandas as pd
from collections import OrderedDict
from math import sqrt
try:
    from scipy.stats import chi2
except ImportError:
    chi2 = None

def load_bundle(path):
    return joblib.load(path)

def prepare_features(df, bundle):
    texts = df['drug_name'].astype(str).tolist()
    v_word = bundle['vectorizer_word']
    v_char = bundle['vectorizer_char']
    Xw = v_word.transform(texts)
    Xc = v_char.transform(texts)
    Xn = np.c_[ [len(t) for t in texts], [len(t.split()) for t in texts] ]
    Xn = csr_matrix(Xn) if 'csr_matrix' in globals() else Xn  # fallback if scipy sparse not imported
    from scipy.sparse import hstack
    X = hstack([Xw, Xc, Xn]).tocsr()
    return X

from scipy.sparse import csr_matrix, hstack  # ensure imported
import xgboost as xgb

def predict_probs(bundle, X):
    label_cols = bundle['label_cols']
    w = bundle.get('ensemble_weights', {'lgb':0.5,'xgb':0.5})
    probs_all = []
    for li, lc in enumerate(label_cols):
        lgb_models = bundle['models']['lgb'][li]
        xgb_models = bundle['models']['xgb'][li]
        p_lgb = []
        if lgb_models:
            for m in lgb_models:
                p_lgb.append(m.predict(X, num_iteration=m.best_iteration))
        p_xgb = []
        if xgb_models:
            dmat = xgb.DMatrix(X)
            for m in xgb_models:
                p_xgb.append(m.predict(dmat))
        p_lgb_mean = np.mean(p_lgb, axis=0) if p_lgb else np.zeros(X.shape[0])
        p_xgb_mean = np.mean(p_xgb, axis=0) if p_xgb else np.zeros(X.shape[0])
        probs = w['lgb']*p_lgb_mean + w['xgb']*p_xgb_mean
        probs_all.append(probs)
    return np.vstack(probs_all).T

def brier_score(p, y):
    return float(np.mean((p - y)**2))

def ece_score(p, y, bins=10):
    edges = np.linspace(0,1,bins+1)
    ece=0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i+1]
        mask = (p>=lo) & (p<hi)
        if mask.sum()==0: continue
        ece += (mask.sum()/len(p))*abs(p[mask].mean() - y[mask].mean())
    return float(ece)

def mcnemar_stat(a_preds, b_preds, y_true):
    # binary predictions arrays
    b = int(((a_preds==0) & (b_preds==1) & (y_true==1)).sum())  # A wrong, B correct
    c = int(((a_preds==1) & (b_preds==0) & (y_true==1)).sum())  # A correct, B wrong
    if b+c == 0:
        return 0.0, 1.0
    stat = (abs(b-c)-1)**2 / (b+c)
    p = chi2.sf(stat, 1) if chi2 else float('nan')
    return float(stat), float(p)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bundle-a', required=True)
    ap.add_argument('--bundle-b', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    bundle_a = load_bundle(args.bundle_a)
    bundle_b = load_bundle(args.bundle_b)
    df = pd.read_csv(args.data)
    label_cols = [c for c in df.columns if c.startswith('label_')]
    if not label_cols:
        raise ValueError('No label_ columns found in dataset.')

    X_a = prepare_features(df, bundle_a)
    X_b = prepare_features(df, bundle_b)
    probs_a = predict_probs(bundle_a, X_a)
    probs_b = predict_probs(bundle_b, X_b)
    y = df[label_cols].values

    thresholds_a = bundle_a.get('ensemble_thresholds', [0.5]*len(label_cols))
    thresholds_b = bundle_b.get('ensemble_thresholds', [0.5]*len(label_cols))

    results = OrderedDict()
    agg_brier_a = []
    agg_brier_b = []
    agg_ece_a = []
    agg_ece_b = []
    mcnemar_stats = []

    for i, lc in enumerate(label_cols):
        pa = probs_a[:,i]
        pb = probs_b[:,i]
        yt = y[:,i]
        brier_a = brier_score(pa, yt)
        brier_b = brier_score(pb, yt)
        ece_a = ece_score(pa, yt)
        ece_b = ece_score(pb, yt)
        pred_a = (pa >= thresholds_a[i]).astype(int)
        pred_b = (pb >= thresholds_b[i]).astype(int)
        stat, pval = mcnemar_stat(pred_a, pred_b, yt)
        results[lc] = {
            'brier_a': brier_a,
            'brier_b': brier_b,
            'ece_a': ece_a,
            'ece_b': ece_b,
            'mcnemar_stat': stat,
            'mcnemar_p': pval
        }
        agg_brier_a.append(brier_a)
        agg_brier_b.append(brier_b)
        agg_ece_a.append(ece_a)
        agg_ece_b.append(ece_b)
        mcnemar_stats.append(stat)

    summary = {
        'aggregate': {
            'brier_mean_a': float(np.mean(agg_brier_a)),
            'brier_mean_b': float(np.mean(agg_brier_b)),
            'ece_mean_a': float(np.mean(agg_ece_a)),
            'ece_mean_b': float(np.mean(agg_ece_b)),
            'mcnemar_stat_median': float(np.median(mcnemar_stats))
        },
        'per_label': results,
        'bundle_a': args.bundle_a,
        'bundle_b': args.bundle_b,
        'data_used': args.data
    }

    with open(args.out,'w') as f:
        json.dump(summary,f,indent=2)
    print(f"Saved comparison metrics to {args.out}")

if __name__ == '__main__':
    main()
