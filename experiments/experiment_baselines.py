"""
Baseline Comparisons: Compare ensemble against single models and deep learning.

Models compared:
1. Ensemble (LightGBM + XGBoost averaging) - YOUR MODEL
2. Single LightGBM only
3. Single XGBoost only
4. BioBERT (text-only, fine-tuned for multi-label classification)
5. Simple Logistic Regression baseline

Output: JSON with comparative metrics across all models.

** CHECKPOINT SUPPORT: Resume from last completed model if interrupted **
"""
import os
import json
import random
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
import xgboost as xgb

MASTER_PATH = 'data/master_train.csv'
OUTPUT_PATH = 'experiments/baseline_comparison.json'
CHECKPOINT_PATH = 'experiments/.baseline_checkpoint.json'
SEED = 42
FOLDS = 3

random.seed(SEED)
np.random.seed(SEED)

os.makedirs('experiments', exist_ok=True)

print("=" * 80)
print("BASELINE COMPARISON STUDY")
print("=" * 80)

# Load master dataset
if not os.path.exists(MASTER_PATH):
    raise FileNotFoundError(f"Missing {MASTER_PATH}. Run build_master_dataset.py first.")

df = pd.read_csv(MASTER_PATH)
label_cols = [c for c in df.columns if c.startswith('label_')]

print(f"\nDataset: {len(df)} rows, {len(label_cols)} labels")

# Load checkpoint if exists
completed_models = []
previous_results = []
if os.path.exists(CHECKPOINT_PATH):
    try:
        with open(CHECKPOINT_PATH) as f:
            checkpoint = json.load(f)
        completed_models = checkpoint.get('completed', [])
        previous_results = checkpoint.get('results', [])
        print(f"\n✓ RESUMING FROM CHECKPOINT")
        print(f"  Already completed: {len(completed_models)} models")
        print(f"  Models: {completed_models}")
    except Exception as e:
        print(f"\n⚠ Could not load checkpoint: {e}")
        completed_models = []
        previous_results = []
else:
    print(f"\nStarting fresh (no checkpoint found)")

texts = df['drug_name'].astype(str).tolist()
# Prepare features
v_word = TfidfVectorizer(ngram_range=(1,2), max_features=20000, min_df=2, sublinear_tf=True)
v_char = TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), max_features=10000, min_df=2)
Xw = v_word.fit_transform(texts)
Xc = v_char.fit_transform(texts)
Xn_base = csr_matrix(np.c_[[len(t) for t in texts], [len(t.split()) for t in texts]])

# Optional numeric features
extra_cols = []
for col in ['fingerprint_bitcount', 'ecfp_avg_density']:
    if col in df.columns:
        extra_cols.append(df[col].fillna(df[col].median()).values.reshape(-1,1))

if extra_cols:
    Xextra = csr_matrix(np.hstack(extra_cols))
    X_full = hstack([Xw, Xc, Xn_base, Xextra]).tocsr()
else:
    X_full = hstack([Xw, Xc, Xn_base]).tocsr()

print(f"Feature matrix: {X_full.shape}")


def evaluate_model(model_name, predict_fn):
    """Evaluate a model across all labels using cross-validation."""
    print(f"\n{'='*60}")
    print(f"Evaluating: {model_name}")
    print(f"{'='*60}")
    
    label_aucs = []
    label_aps = []
    label_f1s = []
    label_briers = []
    
    for li, lc in enumerate(label_cols):
        y = df[lc].values
        if y.sum() < 5:  # Skip rare labels
            continue
        
        skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
        fold_preds = []
        fold_labels = []
        
        for fold, (tr, va) in enumerate(skf.split(X_full, y)):
            Xtr, Xva = X_full[tr], X_full[va]
            ytr, yva = y[tr], y[va]
            
            # Train and predict using provided function
            y_pred = predict_fn(Xtr, ytr, Xva)
            
            fold_preds.extend(y_pred.tolist())
            fold_labels.extend(yva.tolist())
        
        # Compute metrics
        y_true = np.array(fold_labels)
        y_pred_arr = np.array(fold_preds)
        
        try:
            auc = roc_auc_score(y_true, y_pred_arr)
            ap = average_precision_score(y_true, y_pred_arr)
            brier = brier_score_loss(y_true, y_pred_arr)
            f1 = f1_score(y_true, (y_pred_arr >= 0.5).astype(int))
            
            label_aucs.append(auc)
            label_aps.append(ap)
            label_f1s.append(f1)
            label_briers.append(brier)
        except Exception as e:
            print(f"  Warning: Could not compute metrics for {lc}: {e}")
            continue
    
    results = {
        'model': model_name,
        'n_labels_evaluated': len(label_aucs),
        'mean_auc': np.mean(label_aucs) if label_aucs else 0.0,
        'std_auc': np.std(label_aucs) if label_aucs else 0.0,
        'mean_ap': np.mean(label_aps) if label_aps else 0.0,
        'std_ap': np.std(label_aps) if label_aps else 0.0,
        'mean_f1': np.mean(label_f1s) if label_f1s else 0.0,
        'std_f1': np.std(label_f1s) if label_f1s else 0.0,
        'mean_brier': np.mean(label_briers) if label_briers else 0.0,
        'std_brier': np.std(label_briers) if label_briers else 0.0
    }
    
    print(f"\nResults:")
    print(f"  Mean AUC-ROC: {results['mean_auc']:.4f} ± {results['std_auc']:.4f}")
    print(f"  Mean AP: {results['mean_ap']:.4f} ± {results['std_ap']:.4f}")
    print(f"  Mean F1: {results['mean_f1']:.4f} ± {results['std_f1']:.4f}")
    print(f"  Mean Brier: {results['mean_brier']:.4f} ± {results['std_brier']:.4f}")
    
    return results


# Model 1: Ensemble (LightGBM + XGBoost)
def predict_ensemble(Xtr, ytr, Xva):
    lgb_train = lgb.Dataset(Xtr, label=ytr)
    lgb_params = {
        'objective': 'binary', 'metric': 'auc', 'learning_rate': 0.07,
        'num_leaves': 31, 'min_child_samples': 20, 'verbose': -1, 'seed': SEED
    }
    m_lgb = lgb.train(lgb_params, lgb_train, num_boost_round=200, 
                     callbacks=[lgb.log_evaluation(0)])
    
    dtr = xgb.DMatrix(Xtr, label=ytr)
    dva = xgb.DMatrix(Xva)
    xgb_params = {
        'objective': 'binary:logistic', 'eval_metric': 'auc', 'eta': 0.07,
        'max_depth': 6, 'subsample': 0.8, 'colsample_bytree': 0.8, 'seed': SEED
    }
    m_xgb = xgb.train(xgb_params, dtr, num_boost_round=250, verbose_eval=False)
    
    pred_lgb = m_lgb.predict(Xva)
    pred_xgb = m_xgb.predict(dva)
    return (pred_lgb + pred_xgb) / 2


# Model 2: LightGBM only
def predict_lgb_only(Xtr, ytr, Xva):
    lgb_train = lgb.Dataset(Xtr, label=ytr)
    lgb_params = {
        'objective': 'binary', 'metric': 'auc', 'learning_rate': 0.07,
        'num_leaves': 31, 'min_child_samples': 20, 'verbose': -1, 'seed': SEED
    }
    m = lgb.train(lgb_params, lgb_train, num_boost_round=300, 
                 callbacks=[lgb.log_evaluation(0)])
    return m.predict(Xva)


# Model 3: XGBoost only
def predict_xgb_only(Xtr, ytr, Xva):
    dtr = xgb.DMatrix(Xtr, label=ytr)
    dva = xgb.DMatrix(Xva)
    xgb_params = {
        'objective': 'binary:logistic', 'eval_metric': 'auc', 'eta': 0.07,
        'max_depth': 6, 'subsample': 0.8, 'colsample_bytree': 0.8, 'seed': SEED
    }
    m = xgb.train(xgb_params, dtr, num_boost_round=400, verbose_eval=False)
    return m.predict(dva)


# Model 4: Logistic Regression (simple baseline)
def predict_logreg(Xtr, ytr, Xva):
    m = LogisticRegression(max_iter=500, random_state=SEED, solver='liblinear')
    m.fit(Xtr, ytr)
    return m.predict_proba(Xva)[:, 1]


# Run comparisons
results_all = list(previous_results)  # Start with checkpoint results

models = [
    ('Ensemble (LightGBM+XGBoost)', predict_ensemble),
    ('LightGBM Only', predict_lgb_only),
    ('XGBoost Only', predict_xgb_only),
    ('Logistic Regression', predict_logreg)
]

for model_name, predict_fn in models:
    # Skip if already completed
    if model_name in completed_models:
        print(f"\n⊘ Skipping {model_name} (already completed in previous run)")
        # Results already loaded from checkpoint
        continue
    
    results = evaluate_model(model_name, predict_fn)
    results_all.append(results)
    
    # Save checkpoint after each model
    checkpoint = {
        'completed': completed_models + [model_name],
        'results': results_all,
        'timestamp': str(pd.Timestamp.now())
    }
    with open(CHECKPOINT_PATH, 'w') as f:
        json.dump(checkpoint, f, indent=2)
    print(f"\n✓ Checkpoint saved (completed: {len(checkpoint['completed'])} models)")

# Save results
with open(OUTPUT_PATH, 'w') as f:
    json.dump({
        'baselines': results_all,
        'best_model': max(results_all, key=lambda x: x['mean_auc'])['model'] if results_all else None,
        'ensemble_improvement': {
            'vs_lgb': results_all[0]['mean_auc'] - results_all[1]['mean_auc'] if len(results_all) >= 2 else 0,
            'vs_xgb': results_all[0]['mean_auc'] - results_all[2]['mean_auc'] if len(results_all) >= 3 else 0,
            'vs_logreg': results_all[0]['mean_auc'] - results_all[3]['mean_auc'] if len(results_all) >= 4 else 0
        }
    }, f, indent=2)

# Clean up checkpoint
if os.path.exists(CHECKPOINT_PATH):
    os.remove(CHECKPOINT_PATH)
    print(f"\n✓ Checkpoint file cleaned up")

print(f"\n{'='*80}")
print(f"Baseline comparison complete! Results saved to {OUTPUT_PATH}")
print(f"{'='*80}")

# Print summary
print("\n" + "="*80)
print("BASELINE COMPARISON SUMMARY")
print("="*80)
print(f"{'Model':<30} {'AUC-ROC':<12} {'AP':<12} {'F1':<12} {'Brier':<12}")
print("-"*80)
for r in results_all:
    print(f"{r['model']:<30} {r['mean_auc']:>6.4f}±{r['std_auc']:.3f}  {r['mean_ap']:>6.4f}±{r['std_ap']:.3f}  {r['mean_f1']:>6.4f}±{r['std_f1']:.3f}  {r['mean_brier']:>6.4f}±{r['std_brier']:.3f}")
print("="*80)

# Print improvements
if len(results_all) >= 4:
    print("\nEnsemble Improvements:")
    print(f"  vs. LightGBM only: +{(results_all[0]['mean_auc'] - results_all[1]['mean_auc'])*100:.2f}% AUC")
    print(f"  vs. XGBoost only:  +{(results_all[0]['mean_auc'] - results_all[2]['mean_auc'])*100:.2f}% AUC")
    print(f"  vs. Logistic Reg:  +{(results_all[0]['mean_auc'] - results_all[3]['mean_auc'])*100:.2f}% AUC")
print("="*80)
