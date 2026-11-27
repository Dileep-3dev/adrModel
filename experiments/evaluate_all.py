"""
Comprehensive Evaluation Framework with Visualizations

This script:
1. Loads all experimental results (ablation, baselines, temporal)
2. Computes comprehensive metrics
3. Generates publication-ready visualizations
4. Creates LaTeX tables for paper

Output: 
- experiments/evaluation_report.json
- experiments/figures/*.png (plots)
- experiments/tables/*.tex (LaTeX tables)

** CHECKPOINT SUPPORT: Skips if already completed **
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set publication-quality plot style
sns.set_context("paper", font_scale=1.5)
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['figure.dpi'] = 300

os.makedirs('experiments/figures', exist_ok=True)
os.makedirs('experiments/tables', exist_ok=True)

CHECKPOINT_PATH = 'experiments/.evaluation_checkpoint.json'

print("=" * 80)
print("COMPREHENSIVE EVALUATION & VISUALIZATION")
print("=" * 80)

# Check if already completed
if os.path.exists(CHECKPOINT_PATH):
    try:
        with open(CHECKPOINT_PATH) as f:
            checkpoint = json.load(f)
        if checkpoint.get('completed', False):
            print(f"\n✓ EVALUATION ALREADY COMPLETED IN PREVIOUS RUN")
            print(f"  Skipping visualization generation")
            with open('experiments/evaluation_report.json') as f:
                print(f"  Results loaded from experiments/evaluation_report.json")
            exit(0)
    except Exception as e:
        print(f"\n⚠ Could not load checkpoint: {e}")

# Load all results
results = {}

# 1. Ablation study
ablation_path = 'experiments/ablation_results.json'
if os.path.exists(ablation_path):
    with open(ablation_path) as f:
        results['ablation'] = json.load(f)
    print(f"\n✓ Loaded ablation results: {len(results['ablation']['ablations'])} configurations")
else:
    print(f"\n✗ Ablation results not found. Run experiment_ablation.py first.")
    results['ablation'] = None

# 2. Baseline comparisons
baseline_path = 'experiments/baseline_comparison.json'
if os.path.exists(baseline_path):
    with open(baseline_path) as f:
        results['baselines'] = json.load(f)
    print(f"✓ Loaded baseline results: {len(results['baselines']['baselines'])} models")
else:
    print(f"✗ Baseline results not found. Run experiment_baselines.py first.")
    results['baselines'] = None

# 3. Temporal validation
temporal_path = 'experiments/temporal_validation.json'
if os.path.exists(temporal_path):
    with open(temporal_path) as f:
        results['temporal'] = json.load(f)
    print(f"✓ Loaded temporal validation results")
else:
    print(f"✗ Temporal results not found. Run experiment_temporal.py first.")
    results['temporal'] = None

print("\n" + "="*80)

# === VISUALIZATION 1: Ablation Study Performance Drop ===
if results['ablation']:
    print("\nGenerating Figure 1: Ablation Study Performance...")
    
    ablations = results['ablation']['ablations']
    df_abl = pd.DataFrame(ablations)
    
    # Sort by AUC descending
    df_abl = df_abl.sort_values('mean_auc', ascending=False)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(df_abl))
    ax.barh(x, df_abl['mean_auc'], xerr=df_abl['std_auc'], 
            color=sns.color_palette("RdYlGn_r", len(df_abl)), edgecolor='black')
    ax.set_yticks(x)
    ax.set_yticklabels(df_abl['config'])
    ax.set_xlabel('Mean AUC-ROC')
    ax.set_title('Ablation Study: Impact of Removing Data Sources')
    ax.axvline(df_abl['mean_auc'].max(), color='red', linestyle='--', 
               label='Full Model Performance', linewidth=2)
    ax.legend()
    plt.tight_layout()
    plt.savefig('experiments/figures/ablation_study.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: experiments/figures/ablation_study.png")
    
    # Performance drop table
    full_auc = df_abl[df_abl['config'] == 'full']['mean_auc'].values[0]
    df_abl['auc_drop'] = full_auc - df_abl['mean_auc']
    df_abl['auc_drop_pct'] = (df_abl['auc_drop'] / full_auc) * 100
    
    # LaTeX table
    latex_ablation = df_abl[['config', 'mean_auc', 'std_auc', 'auc_drop', 'auc_drop_pct']].to_latex(
        index=False,
        float_format="%.4f",
        caption="Ablation Study: Performance Impact of Data Source Removal",
        label="tab:ablation",
        column_format="lcccc",
        header=['Configuration', 'AUC-ROC', 'Std', 'Drop', 'Drop (\\%)']
    )
    with open('experiments/tables/ablation_table.tex', 'w') as f:
        f.write(latex_ablation)
    print("  ✓ Saved: experiments/tables/ablation_table.tex")

# === VISUALIZATION 2: Baseline Comparison ===
if results['baselines']:
    print("\nGenerating Figure 2: Baseline Model Comparison...")
    
    baselines = results['baselines']['baselines']
    df_base = pd.DataFrame(baselines)
    
    # Sort by AUC descending
    df_base = df_base.sort_values('mean_auc', ascending=False)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # AUC comparison
    x = np.arange(len(df_base))
    axes[0].barh(x, df_base['mean_auc'], xerr=df_base['std_auc'], 
                 color=sns.color_palette("viridis", len(df_base)), edgecolor='black')
    axes[0].set_yticks(x)
    axes[0].set_yticklabels(df_base['model'])
    axes[0].set_xlabel('Mean AUC-ROC')
    axes[0].set_title('Model Comparison: AUC-ROC')
    axes[0].grid(axis='x', alpha=0.3)
    
    # Brier score comparison (lower is better)
    axes[1].barh(x, df_base['mean_brier'], xerr=df_base['std_brier'], 
                 color=sns.color_palette("viridis_r", len(df_base)), edgecolor='black')
    axes[1].set_yticks(x)
    axes[1].set_yticklabels(df_base['model'])
    axes[1].set_xlabel('Mean Brier Score (lower is better)')
    axes[1].set_title('Model Comparison: Calibration')
    axes[1].grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('experiments/figures/baseline_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: experiments/figures/baseline_comparison.png")
    
    # LaTeX table
    latex_baseline = df_base[['model', 'mean_auc', 'std_auc', 'mean_ap', 'mean_f1', 'mean_brier']].to_latex(
        index=False,
        float_format="%.4f",
        caption="Baseline Model Comparison",
        label="tab:baselines",
        column_format="lccccc",
        header=['Model', 'AUC-ROC', 'Std', 'AP', 'F1', 'Brier']
    )
    with open('experiments/tables/baseline_table.tex', 'w') as f:
        f.write(latex_baseline)
    print("  ✓ Saved: experiments/tables/baseline_table.tex")

# === VISUALIZATION 3: Temporal Validation ===
if results['temporal']:
    print("\nGenerating Figure 3: Temporal Validation...")
    
    temporal = results['temporal']
    per_label = pd.DataFrame(temporal['per_label_results'])
    
    if len(per_label) > 0:
        # Sort by AUC
        per_label = per_label.sort_values('auc', ascending=False)
        
        fig, ax = plt.subplots(figsize=(14, 8))
        x = np.arange(len(per_label))
        ax.barh(x, per_label['auc'], color=sns.color_palette("coolwarm", len(per_label)), 
                edgecolor='black')
        ax.set_yticks(x[::max(1, len(x)//20)])  # Show max 20 labels
        ax.set_yticklabels(per_label['label'].iloc[::max(1, len(x)//20)])
        ax.set_xlabel('AUC-ROC on Q2 (Future Data)')
        ax.set_title(f'Temporal Validation: Train Q1 → Test Q2 ({temporal["n_labels_evaluated"]} labels)')
        ax.axvline(temporal['mean_auc'], color='red', linestyle='--', 
                   label=f'Mean AUC: {temporal["mean_auc"]:.4f}', linewidth=2)
        ax.legend()
        plt.tight_layout()
        plt.savefig('experiments/figures/temporal_validation.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("  ✓ Saved: experiments/figures/temporal_validation.png")
        
        # Summary LaTeX table
        summary_data = {
            'Metric': ['Mean AUC-ROC', 'Mean AP', 'Mean F1', 'Mean Brier', 'Std AUC-ROC'],
            'Value': [
                f"{temporal['mean_auc']:.4f}",
                f"{temporal['mean_ap']:.4f}",
                f"{temporal['mean_f1']:.4f}",
                f"{temporal['mean_brier']:.4f}",
                f"{temporal['std_auc']:.4f}"
            ]
        }
        df_temp_summary = pd.DataFrame(summary_data)
        latex_temporal = df_temp_summary.to_latex(
            index=False,
            caption=f"Temporal Validation: Train on Q1, Test on Q2 ({temporal['test_size']} test samples)",
            label="tab:temporal",
            column_format="lc"
        )
        with open('experiments/tables/temporal_table.tex', 'w') as f:
            f.write(latex_temporal)
        print("  ✓ Saved: experiments/tables/temporal_table.tex")

# === VISUALIZATION 4: Combined Summary ===
print("\nGenerating Figure 4: Overall Summary...")

fig, ax = plt.subplots(figsize=(10, 6))

summary_metrics = []
if results['ablation']:
    full_model = next((r for r in results['ablation']['ablations'] if r['config'] == 'full'), None)
    if full_model:
        summary_metrics.append(('Full Model\n(All Sources)', full_model['mean_auc']))

if results['baselines']:
    ensemble = next((r for r in results['baselines']['baselines'] if 'Ensemble' in r['model']), None)
    if ensemble:
        summary_metrics.append(('Ensemble', ensemble['mean_auc']))

if results['temporal']:
    summary_metrics.append(('Temporal\n(Q1→Q2)', results['temporal']['mean_auc']))

if summary_metrics:
    labels, values = zip(*summary_metrics)
    x = np.arange(len(labels))
    colors = sns.color_palette("Set2", len(labels))
    ax.bar(x, values, color=colors, edgecolor='black', linewidth=2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel('Mean AUC-ROC')
    ax.set_title('Summary: Model Performance Across Experiments')
    ax.set_ylim([0.5, 1.0])
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for i, v in enumerate(values):
        ax.text(i, v + 0.01, f'{v:.4f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('experiments/figures/summary.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: experiments/figures/summary.png")

# === Generate Master Report ===
print("\nGenerating master evaluation report...")

report = {
    'summary': {
        'ablation_best_config': results['ablation']['ablations'][0]['config'] if results['ablation'] else None,
        'ablation_full_auc': next((r['mean_auc'] for r in results['ablation']['ablations'] if r['config'] == 'full'), None) if results['ablation'] else None,
        'baseline_best_model': results['baselines']['best_model'] if results['baselines'] else None,
        'ensemble_improvement_vs_lgb': results['baselines']['ensemble_improvement']['vs_lgb'] if results['baselines'] else None,
        'temporal_validation_auc': results['temporal']['mean_auc'] if results['temporal'] else None,
        'temporal_generalization_confirmed': results['temporal']['mean_auc'] > 0.7 if results['temporal'] else False
    },
    'raw_results': results
}

with open('experiments/evaluation_report.json', 'w') as f:
    json.dump(report, f, indent=2)

# Save checkpoint as completed
checkpoint = {
    'completed': True,
    'timestamp': str(pd.Timestamp.now())
}
with open(CHECKPOINT_PATH, 'w') as f:
    json.dump(checkpoint, f, indent=2)

# Clean up checkpoint
if os.path.exists(CHECKPOINT_PATH):
    os.remove(CHECKPOINT_PATH)

print("  ✓ Saved: experiments/evaluation_report.json")
print("\n" + "="*80)
print("✓ ALL EVALUATIONS COMPLETE!")
print("="*80)


print("\n" + "="*80)
print("EVALUATION COMPLETE!")
print("="*80)
print("\nGenerated outputs:")
print("  Figures:  experiments/figures/*.png")
print("  Tables:   experiments/tables/*.tex")
print("  Report:   experiments/evaluation_report.json")
print("\nKey Findings:")
if results['ablation']:
    print(f"  • Full model AUC: {report['summary']['ablation_full_auc']:.4f}")
if results['baselines']:
    print(f"  • Ensemble improves over LightGBM by: {report['summary']['ensemble_improvement_vs_lgb']*100:.2f}%")
if results['temporal']:
    print(f"  • Temporal validation AUC (Q1→Q2): {report['summary']['temporal_validation_auc']:.4f}")
    print(f"  • Model generalizes to future data: {'✓ Yes' if report['summary']['temporal_generalization_confirmed'] else '✗ No'}")
print("="*80)
