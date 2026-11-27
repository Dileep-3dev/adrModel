"""
Master Experiment Runner

Executes all experiments in sequence for publication:
1. Build master dataset with ALL 9 sources
2. Run ablation study
3. Run baseline comparisons
4. Run temporal validation
5. Generate evaluation report and visualizations

Usage:
    python run_all_experiments.py
"""
import os
import sys
import subprocess
import time

print("="*80)
print("MASTER EXPERIMENT RUNNER - PUBLICATION QUALITY RESULTS")
print("="*80)
print("\nThis will run all experiments required for publication:")
print("  1. Ablation Study (data source impact)")
print("  2. Baseline Comparisons (ensemble vs. single models)")
print("  3. Temporal Validation (Q1 → Q2 generalization)")
print("  4. Evaluation & Visualization (figures + tables)")
print("\nEstimated time: 2-6 hours (depending on dataset size)")
print("="*80)

response = input("\nProceed? [y/N]: ")
if response.lower() != 'y':
    print("Aborted.")
    sys.exit(0)

start_time = time.time()

# Ensure master dataset exists
MASTER_PATH = 'data/master_train.csv'
if not os.path.exists(MASTER_PATH):
    print(f"\n✗ Error: {MASTER_PATH} not found.")
    print("Please run build_master_dataset.py first to integrate all data sources.")
    sys.exit(1)

print(f"\n✓ Found master dataset: {MASTER_PATH}")

# Load and verify data sources
import pandas as pd
df = pd.read_csv(MASTER_PATH)
source_cols = [c for c in df.columns if c.startswith('source_')]
print(f"\n✓ Dataset: {len(df)} rows")
print(f"✓ Sources detected: {len(source_cols)}")
for sc in source_cols:
    print(f"    - {sc}: {df[sc].sum():,} rows")

if 'fingerprint_bitcount' in df.columns:
    print(f"✓ ChEMBL fingerprints: {df['fingerprint_bitcount'].notna().sum():,} rows")
if 'ecfp_avg_density' in df.columns:
    print(f"✓ ECFP features: {df['ecfp_avg_density'].notna().sum():,} rows")

print("\n" + "="*80)

experiments = [
    {
        'name': 'Ablation Study',
        'script': 'experiments/experiment_ablation.py',
        'desc': 'Measuring impact of removing each data source'
    },
    {
        'name': 'Baseline Comparison',
        'script': 'experiments/experiment_baselines.py',
        'desc': 'Comparing ensemble vs. single models'
    },
    {
        'name': 'Temporal Validation',
        'script': 'experiments/experiment_temporal.py',
        'desc': 'Train on Q1, test on Q2 (future generalization)'
    },
    {
        'name': 'Evaluation & Visualization',
        'script': 'experiments/evaluate_all.py',
        'desc': 'Generate publication figures and tables'
    }
]

results = []

for i, exp in enumerate(experiments, 1):
    print(f"\n{'='*80}")
    print(f"EXPERIMENT {i}/{len(experiments)}: {exp['name']}")
    print(f"Description: {exp['desc']}")
    print(f"Script: {exp['script']}")
    print(f"{'='*80}\n")
    
    exp_start = time.time()
    
    try:
        result = subprocess.run(
            [sys.executable, exp['script']],
            check=True,
            capture_output=False,
            text=True
        )
        exp_time = time.time() - exp_start
        status = 'SUCCESS'
        print(f"\n✓ {exp['name']} completed in {exp_time/60:.1f} minutes")
    except subprocess.CalledProcessError as e:
        exp_time = time.time() - exp_start
        status = 'FAILED'
        print(f"\n✗ {exp['name']} FAILED after {exp_time/60:.1f} minutes")
        print(f"Error: {e}")
    
    results.append({
        'experiment': exp['name'],
        'status': status,
        'time_minutes': exp_time / 60
    })

total_time = time.time() - start_time

print("\n" + "="*80)
print("ALL EXPERIMENTS COMPLETE!")
print("="*80)
print(f"\nTotal runtime: {total_time/3600:.2f} hours")
print("\nResults Summary:")
for r in results:
    status_icon = '✓' if r['status'] == 'SUCCESS' else '✗'
    print(f"  {status_icon} {r['experiment']:<30} {r['status']:<10} ({r['time_minutes']:.1f} min)")

print("\n" + "="*80)
print("OUTPUTS FOR PUBLICATION:")
print("="*80)
print("\nExperiment Results (JSON):")
print("  • experiments/ablation_results.json")
print("  • experiments/baseline_comparison.json")
print("  • experiments/temporal_validation.json")
print("  • experiments/evaluation_report.json")
print("\nFigures (PNG, 300 DPI):")
print("  • experiments/figures/ablation_study.png")
print("  • experiments/figures/baseline_comparison.png")
print("  • experiments/figures/temporal_validation.png")
print("  • experiments/figures/summary.png")
print("\nLaTeX Tables:")
print("  • experiments/tables/ablation_table.tex")
print("  • experiments/tables/baseline_table.tex")
print("  • experiments/tables/temporal_table.tex")
print("\n" + "="*80)
print("Ready for IEEE publication submission!")
print("="*80)
