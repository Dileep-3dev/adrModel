"""
Publication-ready visualization tools for IEEE paper figures.
Generates high-quality plots for manuscripts with proper styling.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import roc_curve, auc, precision_recall_curve, confusion_matrix
from scipy.stats import bootstrap
import joblib


# IEEE publication style
plt.rcParams.update({
    'font.size': 12,
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 11,
    'figure.titlesize': 18,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05
})


def plot_roc_curves_with_ci(
    y_true: np.ndarray,
    y_probs: Dict[str, np.ndarray],
    label_names: List[str],
    output_path: str = "results/roc_curves.png",
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    top_n: int = 10
):
    """
    Plot ROC curves with confidence intervals for top N labels.
    
    Args:
        y_true: Ground truth labels (n_samples, n_labels)
        y_probs: Dict of model_name -> probabilities (n_samples, n_labels)
        label_names: List of label names
        output_path: Where to save figure
        n_bootstrap: Number of bootstrap samples for CI
        alpha: Significance level for CI
        top_n: Number of labels to plot
    """
    # Select top N labels by prevalence
    label_prev = y_true.sum(axis=0)
    top_indices = np.argsort(label_prev)[-top_n:][::-1]
    
    n_models = len(y_probs)
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.ravel()
    
    colors = ['#7C3AED', '#0EA5E9', '#10B981', '#F59E0B', '#EF4444']
    
    for plot_idx, label_idx in enumerate(top_indices):
        ax = axes[plot_idx]
        label_name = label_names[label_idx]
        y_true_lbl = y_true[:, label_idx]
        
        for model_idx, (model_name, probs) in enumerate(y_probs.items()):
            y_prob_lbl = probs[:, label_idx]
            
            # Compute ROC
            fpr, tpr, _ = roc_curve(y_true_lbl, y_prob_lbl)
            roc_auc = auc(fpr, tpr)
            
            # Bootstrap CI for AUC
            rng = np.random.default_rng(42)
            def auc_metric(indices):
                return auc(*roc_curve(y_true_lbl[indices], y_prob_lbl[indices])[:2])
            
            try:
                res = bootstrap(
                    (np.arange(len(y_true_lbl)),),
                    auc_metric,
                    n_resamples=n_bootstrap,
                    random_state=rng,
                    method='percentile'
                )
                ci_low, ci_high = res.confidence_interval
            except Exception:
                ci_low, ci_high = roc_auc, roc_auc
            
            # Plot
            color = colors[model_idx % len(colors)]
            ax.plot(fpr, tpr, color=color, lw=2,
                   label=f'{model_name} (AUC={roc_auc:.3f}, 95% CI=[{ci_low:.3f}, {ci_high:.3f}])')
        
        # Diagonal
        ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.3)
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(f'{label_name}\n(n={int(y_true_lbl.sum())})', fontsize=12)
        ax.legend(loc='lower right', fontsize=8)
        ax.grid(alpha=0.3)
    
    plt.suptitle('ROC Curves with 95% Confidence Intervals (Top 10 Labels)', fontsize=16, y=1.00)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"✓ Saved ROC curves to {output_path}")


def plot_pr_curves(
    y_true: np.ndarray,
    y_probs: Dict[str, np.ndarray],
    label_names: List[str],
    output_path: str = "results/pr_curves.png",
    top_n: int = 10
):
    """
    Plot precision-recall curves for top N labels.
    """
    label_prev = y_true.sum(axis=0)
    top_indices = np.argsort(label_prev)[-top_n:][::-1]
    
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.ravel()
    colors = ['#7C3AED', '#0EA5E9', '#10B981', '#F59E0B', '#EF4444']
    
    for plot_idx, label_idx in enumerate(top_indices):
        ax = axes[plot_idx]
        label_name = label_names[label_idx]
        y_true_lbl = y_true[:, label_idx]
        baseline = y_true_lbl.sum() / len(y_true_lbl)
        
        for model_idx, (model_name, probs) in enumerate(y_probs.items()):
            y_prob_lbl = probs[:, label_idx]
            precision, recall, _ = precision_recall_curve(y_true_lbl, y_prob_lbl)
            pr_auc = auc(recall, precision)
            
            color = colors[model_idx % len(colors)]
            ax.plot(recall, precision, color=color, lw=2,
                   label=f'{model_name} (AUC={pr_auc:.3f})')
        
        ax.axhline(baseline, color='k', linestyle='--', lw=1, alpha=0.3, label=f'Baseline={baseline:.3f}')
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title(f'{label_name}\n(n={int(y_true_lbl.sum())})', fontsize=12)
        ax.legend(loc='best', fontsize=8)
        ax.grid(alpha=0.3)
    
    plt.suptitle('Precision-Recall Curves (Top 10 Labels)', fontsize=16, y=1.00)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"✓ Saved PR curves to {output_path}")


def plot_confusion_matrices(
    y_true: np.ndarray,
    y_preds: Dict[str, np.ndarray],
    label_names: List[str],
    output_path: str = "results/confusion_matrices.png",
    top_n: int = 6
):
    """
    Plot confusion matrices for top N labels.
    """
    label_prev = y_true.sum(axis=0)
    top_indices = np.argsort(label_prev)[-top_n:][::-1]
    
    n_models = len(y_preds)
    fig, axes = plt.subplots(top_n, n_models, figsize=(4 * n_models, 3.5 * top_n))
    if top_n == 1:
        axes = axes.reshape(1, -1)
    if n_models == 1:
        axes = axes.reshape(-1, 1)
    
    for row_idx, label_idx in enumerate(top_indices):
        label_name = label_names[label_idx]
        y_true_lbl = y_true[:, label_idx]
        
        for col_idx, (model_name, preds) in enumerate(y_preds.items()):
            ax = axes[row_idx, col_idx]
            y_pred_lbl = preds[:, label_idx]
            
            cm = confusion_matrix(y_true_lbl, y_pred_lbl)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                       xticklabels=['Negative', 'Positive'],
                       yticklabels=['Negative', 'Positive'],
                       cbar=False)
            
            ax.set_title(f'{label_name} - {model_name}', fontsize=11)
            ax.set_xlabel('Predicted')
            ax.set_ylabel('True')
    
    plt.suptitle('Confusion Matrices (Top 6 Labels)', fontsize=16, y=1.00)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"✓ Saved confusion matrices to {output_path}")


def plot_label_cooccurrence(
    y_true: np.ndarray,
    label_names: List[str],
    output_path: str = "results/label_cooccurrence.png",
    top_n: int = 30
):
    """
    Plot label co-occurrence heatmap.
    """
    # Select top N labels by prevalence
    label_prev = y_true.sum(axis=0)
    top_indices = np.argsort(label_prev)[-top_n:][::-1]
    
    y_top = y_true[:, top_indices]
    labels_top = [label_names[i] for i in top_indices]
    
    # Co-occurrence matrix
    cooc = y_top.T @ y_top
    # Normalize by geometric mean of prevalences
    diag = np.diag(cooc)
    norm = np.sqrt(np.outer(diag, diag))
    cooc_norm = cooc / (norm + 1e-10)
    
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(cooc_norm, annot=False, cmap='YlOrRd', ax=ax,
               xticklabels=labels_top, yticklabels=labels_top,
               vmin=0, vmax=1, cbar_kws={'label': 'Normalized Co-occurrence'})
    ax.set_title('Label Co-occurrence Heatmap (Top 30)', fontsize=16)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"✓ Saved co-occurrence heatmap to {output_path}")


def plot_calibration_comparison(
    y_true: np.ndarray,
    y_probs: Dict[str, np.ndarray],
    output_path: str = "results/calibration_curves.png",
    n_bins: int = 10
):
    """
    Plot calibration curves for all models.
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = ['#7C3AED', '#0EA5E9', '#10B981', '#F59E0B', '#EF4444']
    
    for model_idx, (model_name, probs) in enumerate(y_probs.items()):
        y_true_flat = y_true.ravel()
        y_prob_flat = probs.ravel()
        
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        bin_ids = np.digitize(y_prob_flat, bins) - 1
        bin_ids = np.clip(bin_ids, 0, n_bins - 1)
        
        bin_acc = np.zeros(n_bins)
        bin_conf = np.zeros(n_bins)
        bin_count = np.zeros(n_bins)
        
        for b in range(n_bins):
            mask = bin_ids == b
            if np.any(mask):
                bin_acc[b] = np.mean(y_true_flat[mask])
                bin_conf[b] = np.mean(y_prob_flat[mask])
                bin_count[b] = np.sum(mask)
            else:
                bin_acc[b] = np.nan
                bin_conf[b] = (bins[b] + bins[b + 1]) / 2.0
        
        valid = bin_count > 0
        ece = np.sum((bin_count[valid] / bin_count[valid].sum()) * np.abs(bin_acc[valid] - bin_conf[valid]))
        
        color = colors[model_idx % len(colors)]
        ax.plot(bin_conf[valid], bin_acc[valid], 'o-', color=color, lw=2, markersize=8,
               label=f'{model_name} (ECE={ece:.4f})')
    
    ax.plot([0, 1], [0, 1], 'k--', lw=2, alpha=0.5, label='Perfect Calibration')
    ax.set_xlabel('Mean Predicted Probability', fontsize=14)
    ax.set_ylabel('Fraction of Positives', fontsize=14)
    ax.set_title('Calibration Curves (Reliability Diagram)', fontsize=16)
    ax.legend(loc='upper left', fontsize=12)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"✓ Saved calibration curves to {output_path}")


def plot_uncertainty_distributions(
    y_probs: Dict[str, np.ndarray],
    output_path: str = "results/uncertainty_distributions.png"
):
    """
    Plot entropy distributions for all models.
    """
    fig, axes = plt.subplots(1, len(y_probs), figsize=(6 * len(y_probs), 5))
    if len(y_probs) == 1:
        axes = [axes]
    
    colors = ['#7C3AED', '#0EA5E9', '#10B981', '#F59E0B', '#EF4444']
    
    for idx, (model_name, probs) in enumerate(y_probs.items()):
        ax = axes[idx]
        probs_flat = probs.ravel()
        probs_flat = np.clip(probs_flat, 1e-10, 1 - 1e-10)
        entropy = -probs_flat * np.log2(probs_flat) - (1 - probs_flat) * np.log2(1 - probs_flat)
        
        color = colors[idx % len(colors)]
        ax.hist(entropy, bins=50, color=color, alpha=0.7, edgecolor='black')
        ax.axvline(np.mean(entropy), color='red', linestyle='--', lw=2, label=f'Mean={np.mean(entropy):.3f}')
        ax.axvline(np.median(entropy), color='orange', linestyle='--', lw=2, label=f'Median={np.median(entropy):.3f}')
        ax.set_xlabel('Entropy (bits)', fontsize=14)
        ax.set_ylabel('Frequency', fontsize=14)
        ax.set_title(f'{model_name}', fontsize=14)
        ax.legend(fontsize=11)
        ax.grid(alpha=0.3)
    
    plt.suptitle('Prediction Uncertainty Distributions', fontsize=16, y=1.00)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"✓ Saved uncertainty distributions to {output_path}")


def generate_all_figures(
    test_csv: str,
    model_bundles: Dict[str, str],
    output_dir: str = "results"
):
    """
    Generate all publication-ready figures from test CSV and model bundles.
    
    Args:
        test_csv: Path to test CSV with drug_name and label_* columns
        model_bundles: Dict of model_name -> bundle_path
        output_dir: Where to save figures
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # Load test data
    df_test = pd.read_csv(test_csv)
    text_col = "drug_name" if "drug_name" in df_test.columns else "text"
    texts = df_test[text_col].astype(str).tolist()
    
    label_cols = [c for c in df_test.columns if c.startswith("label_")]
    y_true = df_test[label_cols].values
    
    # Load models and predict
    y_probs = {}
    y_preds = {}
    label_names = None
    
    for model_name, bundle_path in model_bundles.items():
        print(f"Loading {model_name} from {bundle_path}...")
        bundle = joblib.load(bundle_path)
        
        # Predict (simplified - adapt to your predict_texts function)
        from app import predict_texts
        outputs, labels, thresholds = predict_texts(bundle, texts, top_k=5)
        probs = np.array([o["probs"] for o in outputs])
        preds = (probs >= thresholds).astype(int)
        
        y_probs[model_name] = probs
        y_preds[model_name] = preds
        if label_names is None:
            label_names = labels
    
    # Generate all figures
    print("\n📊 Generating publication figures...\n")
    
    plot_roc_curves_with_ci(y_true, y_probs, label_names,
                            output_path=f"{output_dir}/roc_curves.png")
    
    plot_pr_curves(y_true, y_probs, label_names,
                  output_path=f"{output_dir}/pr_curves.png")
    
    plot_confusion_matrices(y_true, y_preds, label_names,
                           output_path=f"{output_dir}/confusion_matrices.png")
    
    plot_label_cooccurrence(y_true, label_names,
                           output_path=f"{output_dir}/label_cooccurrence.png")
    
    plot_calibration_comparison(y_true, y_probs,
                               output_path=f"{output_dir}/calibration_curves.png")
    
    plot_uncertainty_distributions(y_probs,
                                  output_path=f"{output_dir}/uncertainty_distributions.png")
    
    print(f"\n✓ All figures saved to {output_dir}/")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate IEEE publication figures")
    parser.add_argument("--test-csv", required=True, help="Path to test CSV")
    parser.add_argument("--models", nargs="+", required=True, help="Model bundle paths")
    parser.add_argument("--names", nargs="+", required=True, help="Model names")
    parser.add_argument("--output", default="results", help="Output directory")
    
    args = parser.parse_args()
    
    if len(args.models) != len(args.names):
        raise ValueError("Number of models and names must match")
    
    model_bundles = dict(zip(args.names, args.models))
    generate_all_figures(args.test_csv, model_bundles, args.output)
