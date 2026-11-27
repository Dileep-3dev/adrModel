"""
Ablation Study: Remove each data source incrementally to measure performance impact.

This script trains ensemble models with different data source combinations:
1. Full model (all 9 sources)
2. Remove FAERS
3. Remove ChEMBL fingerprints
4. Remove ECFP features
5. Remove SIDER
6. Remove AEOLUS
7. Remove Clinical Trials
8. Remove Drugs.com
9. Remove Unified dataset
10. Base only (minimal)

Output: JSON with performance metrics per ablation configuration.

** CHECKPOINT SUPPORT: Resume from last completed configuration if interrupted **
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
import lightgbm as lgb
import xgboost as xgb

MASTER_PATH = 'data/master_train.csv'
OUTPUT_PATH = 'experiments/ablation_results.json'
CHECKPOINT_PATH = 'experiments/.ablation_checkpoint.json'
SEED = 42
FOLDS = 3

random.seed(SEED)
np.random.seed(SEED)

os.makedirs('experiments', exist_ok=True)

print("=" * 80)
print("ABLATION STUDY: Data Source Impact Analysis")
print("=" * 80)

# Load master dataset
if not os.path.exists(MASTER_PATH):
    raise FileNotFoundError(f"Missing {MASTER_PATH}. Run build_master_dataset.py first.")

df_full = pd.read_csv(MASTER_PATH)
label_cols = [c for c in df_full.columns if c.startswith('label_')]
source_cols = [c for c in df_full.columns if c.startswith('source_')]

print(f"\nFull dataset: {len(df_full)} rows, {len(label_cols)} labels")
print(f"Source columns: {source_cols}")

# Load checkpoint if exists
completed_configs = []
previous_results = {}
if os.path.exists(CHECKPOINT_PATH):
    try:
        with open(CHECKPOINT_PATH) as f:
            checkpoint = json.load(f)
        completed_configs = checkpoint.get('completed', [])
        # Store previous results by config name for easy lookup
        for result in checkpoint.get('results', []):
            previous_results[result['config']] = result
        print(f"\n✓ RESUMING FROM CHECKPOINT")
        print(f"  Already completed: {len(completed_configs)} configurations")
        print(f"  Configs: {completed_configs}")
    except Exception as e:
        print(f"\n⚠ Could not load checkpoint: {e}")
        completed_configs = []
        previous_results = {}
else:
    print(f"\nStarting fresh (no checkpoint found)")


# Define ablation configurations
ablations = {
    'full': [],  # No sources removed
    'no_faers': ['source_faers'],
    'no_chembl': ['fingerprint_bitcount'],
    'no_ecfp': ['ecfp_avg_density'],
    'no_sider': ['source_sider'],
    'no_aeolus': ['source_aeolus'],
    'no_clinical_trials': ['source_clinical_trials'],
    'no_drugs_com': ['source_drugs_com'],
    'no_unified': ['source_unified'],
    'base_only': ['source_faers', 'source_sider', 'source_aeolus', 'source_clinical_trials', 
                   'source_drugs_com', 'source_unified', 'fingerprint_bitcount', 'ecfp_avg_density']
}


def train_and_evaluate(df, name):
    """Train ensemble and return metrics."""
    print(f"\n{'='*60}")
    print(f"Training: {name}")
    print(f"Dataset size: {len(df)} rows")
    print(f"{'='*60}")
    
    texts = df['drug_name'].astype(str).tolist()
    
    # Vectorizers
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
        X = hstack([Xw, Xc, Xn_base, Xextra]).tocsr()
    else:
        X = hstack([Xw, Xc, Xn_base]).tocsr()
    
    print(f"Feature matrix: {X.shape}")
    
    # Aggregate metrics across labels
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
        
        for fold, (tr, va) in enumerate(skf.split(X, y)):
            Xtr, Xva = X[tr], X[va]
            ytr, yva = y[tr], y[va]
            
            # LightGBM
            lgb_train = lgb.Dataset(Xtr, label=ytr)
            lgb_val = lgb.Dataset(Xva, label=yva, reference=lgb_train)
            lgb_params = {
                'objective': 'binary',
                'metric': 'auc',
                'learning_rate': 0.07,
                'num_leaves': 31,
                'min_child_samples': 20,
                'verbose': -1,
                'seed': SEED
            }
            m_lgb = lgb.train(lgb_params, lgb_train, num_boost_round=200, 
                            valid_sets=[lgb_val], 
                            callbacks=[lgb.early_stopping(30), lgb.log_evaluation(0)])
            
            # XGBoost
            dtr = xgb.DMatrix(Xtr, label=ytr)
            dva = xgb.DMatrix(Xva, label=yva)
            xgb_params = {
                'objective': 'binary:logistic',
                'eval_metric': 'auc',
                'eta': 0.07,
                'max_depth': 6,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'seed': SEED
            }
            m_xgb = xgb.train(xgb_params, dtr, num_boost_round=250, 
                            evals=[(dva,'val')], 
                            early_stopping_rounds=30, 
                            verbose_eval=False)
            
            # Ensemble predictions
            pred_lgb = m_lgb.predict(Xva)
            pred_xgb = m_xgb.predict(dva)
            pred_ens = (pred_lgb + pred_xgb) / 2
            
            fold_preds.extend(pred_ens.tolist())
            fold_labels.extend(yva.tolist())
        
        # Compute metrics for this label
        y_true = np.array(fold_labels)
        y_pred = np.array(fold_preds)
        
        try:
            auc = roc_auc_score(y_true, y_pred)
            ap = average_precision_score(y_true, y_pred)
            brier = brier_score_loss(y_true, y_pred)
            # F1 at threshold 0.5
            f1 = f1_score(y_true, (y_pred >= 0.5).astype(int))
            
            label_aucs.append(auc)
            label_aps.append(ap)
            label_f1s.append(f1)
            label_briers.append(brier)
        except Exception as e:
            print(f"  Warning: Could not compute metrics for {lc}: {e}")
            continue
    
    # Aggregate results
    results = {
        'config': name,
        'n_rows': len(df),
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
    
    print(f"\nResults for {name}:")
    print(f"  Mean AUC-ROC: {results['mean_auc']:.4f} ± {results['std_auc']:.4f}")
    print(f"  Mean AP (PR-AUC): {results['mean_ap']:.4f} ± {results['std_ap']:.4f}")
    print(f"  Mean F1: {results['mean_f1']:.4f} ± {results['std_f1']:.4f}")
    print(f"  Mean Brier: {results['mean_brier']:.4f} ± {results['std_brier']:.4f}")
    
    return results


# Run ablation study
all_results = []

for config_name, cols_to_remove in ablations.items():
    # Skip already completed configurations
    if config_name in completed_configs:
        print(f"\n⊘ Skipping {config_name} (already completed in previous run)")
        # Use previously saved results
        if config_name in previous_results:
            all_results.append(previous_results[config_name])
            print(f"  ✓ Loaded cached results: AUC={previous_results[config_name]['mean_auc']:.4f}")
        continue
    
    # Filter dataset
    if not cols_to_remove:
        df_config = df_full.copy()
    else:
        # Remove rows where any of the specified sources is the ONLY source
        # Or remove corresponding feature columns
        df_config = df_full.copy()
        
        # Remove feature columns if they exist
        for col in cols_to_remove:
            if col in df_config.columns:
                if col.startswith('source_'):
                    # Filter out rows where this is the only source
                    other_sources = [c for c in source_cols if c != col and c in df_config.columns]
                    if other_sources:
                        # Keep rows that have at least one other source
                        mask = df_config[other_sources].sum(axis=1) > 0
                        df_config = df_config[mask]
                else:
                    # Remove feature column
                    df_config = df_config.drop(columns=[col])
    
    if len(df_config) < 100:
        print(f"\nSkipping {config_name}: insufficient data ({len(df_config)} rows)")
        continue
    
    results = train_and_evaluate(df_config, config_name)
    all_results.append(results)
    
    # Save checkpoint after each configuration
    checkpoint = {
        'completed': completed_configs + [config_name],
        'results': all_results,
        'timestamp': str(pd.Timestamp.now())
    }
    with open(CHECKPOINT_PATH, 'w') as f:
        json.dump(checkpoint, f, indent=2)
    print(f"\n✓ Checkpoint saved (completed: {len(checkpoint['completed'])} configs)")

# Save results
with open(OUTPUT_PATH, 'w') as f:
    json.dump({
        'ablations': all_results,
        'summary': {
            'full_model_auc': next((r['mean_auc'] for r in all_results if r['config'] == 'full'), None),
            'performance_drops': [
                {
                    'config': r['config'],
                    'auc_drop': next((rr['mean_auc'] for rr in all_results if rr['config'] == 'full'), 0) - r['mean_auc']
                }
                for r in all_results if r['config'] != 'full'
            ]
        }
    }, f, indent=2)

# Clean up checkpoint file
if os.path.exists(CHECKPOINT_PATH):
    os.remove(CHECKPOINT_PATH)
    print(f"\n✓ Checkpoint file cleaned up")

print(f"\n{'='*80}")
print(f"Ablation study complete! Results saved to {OUTPUT_PATH}")
print(f"{'='*80}")

# Print summary
print("\n" + "="*80)
print("ABLATION SUMMARY")
print("="*80)
print(f"{'Configuration':<25} {'AUC-ROC':<12} {'AP':<12} {'F1':<12} {'Brier':<12}")
print("-"*80)
for r in all_results:
    print(f"{r['config']:<25} {r['mean_auc']:>6.4f}±{r['std_auc']:.3f}  {r['mean_ap']:>6.4f}±{r['std_ap']:.3f}  {r['mean_f1']:>6.4f}±{r['std_f1']:.3f}  {r['mean_brier']:>6.4f}±{r['std_brier']:.3f}")
print("="*80)
