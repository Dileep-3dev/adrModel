"""
Train a new ensemble model on master_train.csv with multi-modal features.
Features:
  - TF-IDF word (1-2 grams)
  - TF-IDF char (3-5 char_wb)
  - Numeric: length, word_count
  - Optional numeric: fingerprint_bitcount (if present)
  - Optional numeric: ecfp_avg_density (if present)

This is a simplified retraining script; adjust folds/hyperparams for full run.
"""
import os
import json
import random
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb
import xgboost as xgb

MASTER_PATH = 'data/master_train.csv'
OUTPUT_PATH = 'models/ovr_ensemble_bundle_new.joblib'
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
FOLDS = 3  # increase for production

if not os.path.exists(MASTER_PATH):
    raise FileNotFoundError(f"Missing {MASTER_PATH}. Run build_master_dataset.py first.")

df = pd.read_csv(MASTER_PATH)
label_cols = [c for c in df.columns if c.startswith('label_')]
print(f"Rows: {len(df)}, Labels: {len(label_cols)}")

texts = df['drug_name'].astype(str).tolist()

# Vectorizers
v_word = TfidfVectorizer(ngram_range=(1,2), max_features=20000, min_df=2, sublinear_tf=True)
v_char = TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), max_features=10000, min_df=2)
Xw = v_word.fit_transform(texts)
Xc = v_char.fit_transform(texts)
Xn_base = csr_matrix(np.c_[ [len(t) for t in texts], [len(t.split()) for t in texts] ])

# Optional numeric features
extra_cols = []
for col in ['fingerprint_bitcount','ecfp_avg_density']:
    if col in df.columns:
        extra_cols.append(df[col].fillna(df[col].median()).values.reshape(-1,1))
if extra_cols:
    Xextra = csr_matrix(np.hstack(extra_cols))
    X = hstack([Xw, Xc, Xn_base, Xextra]).tocsr()
else:
    X = hstack([Xw, Xc, Xn_base]).tocsr()
print(f"Feature matrix: {X.shape}")

# Per-label model lists
models_lgb = []
models_xgb = []
thresholds = []

for li, lc in enumerate(label_cols):
    y = df[lc].values
    if y.sum() < 5:
        models_lgb.append([])
        models_xgb.append([])
        thresholds.append(0.5)
        continue
    skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    fold_lgb = []
    fold_xgb = []
    for fold, (tr, va) in enumerate(skf.split(X, y)):
        Xtr, Xva = X[tr], X[va]
        ytr, yva = y[tr], y[va]
        # LightGBM
        lgb_train = lgb.Dataset(Xtr, label=ytr)
        lgb_val = lgb.Dataset(Xva, label=yva, reference=lgb_train)
        lgb_params = {
            'objective':'binary','metric':'auc','learning_rate':0.07,'num_leaves':31,
            'min_child_samples':20,'verbose':-1,'seed':SEED
        }
        m_lgb = lgb.train(lgb_params, lgb_train, num_boost_round=300, valid_sets=[lgb_val], callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)])
        fold_lgb.append(m_lgb)
        # XGBoost
        dtr = xgb.DMatrix(Xtr, label=ytr)
        dva = xgb.DMatrix(Xva, label=yva)
        xgb_params = {
            'objective':'binary:logistic','eval_metric':'auc','eta':0.07,'max_depth':6,'subsample':0.8,'colsample_bytree':0.8,'seed':SEED
        }
        m_xgb = xgb.train(xgb_params, dtr, num_boost_round=400, evals=[(dva,'val')], early_stopping_rounds=50, verbose_eval=False)
        fold_xgb.append(m_xgb)
    models_lgb.append(fold_lgb)
    models_xgb.append(fold_xgb)
    # Simple threshold: mean positive probability across validation folds (placeholder)
    # Using last fold validation probabilities
    if fold_lgb:
        dva_last = xgb.DMatrix(Xva)
        # approximate: use lgb last fold
        lgb_probs = fold_lgb[-1].predict(Xva, num_iteration=fold_lgb[-1].best_iteration)
        thresholds.append(float(np.clip(lgb_probs.mean(),0.2,0.8)))
    else:
        thresholds.append(0.5)

bundle = {
    'vectorizer_word': v_word,
    'vectorizer_char': v_char,
    'label_cols': label_cols,
    'models': {
        'lgb': models_lgb,
        'xgb': models_xgb
    },
    'ensemble_weights': {'lgb':0.5,'xgb':0.5},
    'ensemble_thresholds': thresholds,
    'metadata': {
        'source':'master_train.csv',
        'feature_shape': X.shape,
        'num_labels': len(label_cols),
        'seed': SEED,
        'folds': FOLDS
    }
}

os.makedirs('models', exist_ok=True)
joblib.dump(bundle, OUTPUT_PATH)
print(f"✓ Saved new ensemble to {OUTPUT_PATH}")

# ---- Simple Training-Set Metrics (Calibration + Brier) ----
def predict_probs(bundle, X):
    label_cols = bundle['label_cols']
    w = bundle['ensemble_weights']
    probs_all = []
    for li, lc in enumerate(label_cols):
        # LightGBM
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
        if p_lgb:
            p_lgb_mean = np.mean(np.vstack(p_lgb), axis=0)
        else:
            p_lgb_mean = np.zeros(X.shape[0])
        if p_xgb:
            p_xgb_mean = np.mean(np.vstack(p_xgb), axis=0)
        else:
            p_xgb_mean = np.zeros(X.shape[0])
        probs = w['lgb']*p_lgb_mean + w['xgb']*p_xgb_mean
        probs_all.append(probs)
    return np.vstack(probs_all).T  # shape (n_samples, n_labels)

def brier_score(probs, y):
    return float(np.mean((probs - y)**2))

def expected_calibration_error(probs, y, bins=10):
    ece = 0.0
    bin_edges = np.linspace(0,1,bins+1)
    for b in range(bins):
        lo, hi = bin_edges[b], bin_edges[b+1]
        mask = (probs>=lo) & (probs<hi)
        if mask.sum()==0:
            continue
        avg_conf = probs[mask].mean()
        avg_acc = y[mask].mean()
        ece += (mask.sum()/len(probs))*abs(avg_conf-avg_acc)
    return float(ece)

Y = df[label_cols].values
probs_matrix = predict_probs(bundle, X)
metrics = {}
per_label = {}
for i, lc in enumerate(label_cols):
    p = probs_matrix[:,i]
    y_true = Y[:,i]
    bs = brier_score(p, y_true)
    ece = expected_calibration_error(p, y_true)
    per_label[lc] = {'brier': bs, 'ece': ece}
metrics['per_label'] = per_label
metrics['aggregate_brier_mean'] = float(np.mean([v['brier'] for v in per_label.values()]))
metrics['aggregate_ece_mean'] = float(np.mean([v['ece'] for v in per_label.values()]))
metrics['num_labels_evaluated'] = len(label_cols)

with open('models/ovr_ensemble_metrics_new.json','w') as f:
    json.dump(metrics,f,indent=2)
print('Saved metrics: models/ovr_ensemble_metrics_new.json')
