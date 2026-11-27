"""
Pre-Experiment Verification Script

Checks that all requirements are met before running experiments:
- Master dataset exists and has all 9 sources
- All experiment scripts are present
- Required packages are installed
- Directory structure is correct

Run this before executing run_all_experiments.py
"""
import os
import sys

print("="*80)
print("PRE-EXPERIMENT VERIFICATION")
print("="*80)

errors = []
warnings = []
checks_passed = 0
total_checks = 0

# Check 1: Master dataset
total_checks += 1
print("\n[1/7] Checking master dataset...")
MASTER_PATH = 'data/master_train.csv'
if os.path.exists(MASTER_PATH):
    import pandas as pd
    df = pd.read_csv(MASTER_PATH)
    label_cols = [c for c in df.columns if c.startswith('label_')]
    source_cols = [c for c in df.columns if c.startswith('source_')]
    
    print(f"  ✓ Found: {MASTER_PATH}")
    print(f"  ✓ Rows: {len(df):,}")
    print(f"  ✓ Labels: {len(label_cols)}")
    print(f"  ✓ Source columns: {len(source_cols)}")
    
    # Verify sources
    expected_sources = ['source_base', 'source_unified', 'source_drugs_com', 
                       'source_sider', 'source_aeolus', 'source_faers', 
                       'source_clinical_trials']
    missing_sources = [s for s in expected_sources if s not in source_cols]
    if missing_sources:
        warnings.append(f"Missing source flags: {missing_sources}")
        print(f"  ⚠ Warning: Some expected sources not found: {missing_sources}")
    else:
        print(f"  ✓ All 7 source flags present")
    
    # Check feature columns
    if 'fingerprint_bitcount' in df.columns:
        print(f"  ✓ ChEMBL fingerprints: {df['fingerprint_bitcount'].notna().sum():,} rows")
    else:
        warnings.append("ChEMBL fingerprint_bitcount column not found")
        print(f"  ⚠ ChEMBL fingerprints (fingerprint_bitcount) not found")
    
    if 'ecfp_avg_density' in df.columns:
        print(f"  ✓ ECFP features: {df['ecfp_avg_density'].notna().sum():,} rows")
    else:
        warnings.append("ECFP ecfp_avg_density column not found")
        print(f"  ⚠ ECFP features (ecfp_avg_density) not found")
    
    if len(df) < 1000:
        warnings.append(f"Dataset very small ({len(df)} rows). Results may be unreliable.")
        print(f"  ⚠ Dataset is small ({len(df)} rows)")
    
    checks_passed += 1
else:
    errors.append(f"Master dataset not found: {MASTER_PATH}")
    print(f"  ✗ Master dataset not found: {MASTER_PATH}")
    print(f"     Run: python tools/build_master_dataset.py [args] --out {MASTER_PATH}")

# Check 2: Experiment scripts
total_checks += 1
print("\n[2/7] Checking experiment scripts...")
scripts = [
    'experiments/experiment_ablation.py',
    'experiments/experiment_baselines.py',
    'experiments/experiment_temporal.py',
    'experiments/evaluate_all.py'
]
missing_scripts = [s for s in scripts if not os.path.exists(s)]
if missing_scripts:
    errors.append(f"Missing experiment scripts: {missing_scripts}")
    print(f"  ✗ Missing scripts: {missing_scripts}")
else:
    print(f"  ✓ All 4 experiment scripts present")
    checks_passed += 1

# Check 3: Master runner
total_checks += 1
print("\n[3/7] Checking master runner...")
if os.path.exists('run_all_experiments.py'):
    print(f"  ✓ Master runner present: run_all_experiments.py")
    checks_passed += 1
else:
    warnings.append("Master runner not found (optional)")
    print(f"  ⚠ run_all_experiments.py not found (can run experiments manually)")

# Check 4: Output directories
total_checks += 1
print("\n[4/7] Checking output directories...")
os.makedirs('experiments', exist_ok=True)
os.makedirs('experiments/figures', exist_ok=True)
os.makedirs('experiments/tables', exist_ok=True)
print(f"  ✓ Created/verified: experiments/")
print(f"  ✓ Created/verified: experiments/figures/")
print(f"  ✓ Created/verified: experiments/tables/")
checks_passed += 1

# Check 5: Required packages
total_checks += 1
print("\n[5/7] Checking required packages...")
required_packages = {
    'pandas': 'pandas',
    'numpy': 'numpy',
    'sklearn': 'scikit-learn',
    'lightgbm': 'lightgbm',
    'xgboost': 'xgboost',
    'matplotlib': 'matplotlib',
    'seaborn': 'seaborn',
    'scipy': 'scipy'
}

missing_packages = []
for pkg, pip_name in required_packages.items():
    try:
        __import__(pkg)
        print(f"  ✓ {pip_name}")
    except ImportError:
        missing_packages.append(pip_name)
        print(f"  ✗ {pip_name} not installed")

if missing_packages:
    errors.append(f"Missing packages: {missing_packages}")
    print(f"\n  Install with: pip install {' '.join(missing_packages)}")
else:
    checks_passed += 1

# Check 6: Python version
total_checks += 1
print("\n[6/7] Checking Python version...")
py_version = sys.version_info
if py_version.major >= 3 and py_version.minor >= 7:
    print(f"  ✓ Python {py_version.major}.{py_version.minor}.{py_version.micro}")
    checks_passed += 1
else:
    warnings.append(f"Python version {py_version.major}.{py_version.minor} may be too old. Recommend 3.7+")
    print(f"  ⚠ Python {py_version.major}.{py_version.minor} (recommend 3.7+)")

# Check 7: Disk space estimate
total_checks += 1
print("\n[7/7] Checking disk space...")
try:
    import shutil
    total, used, free = shutil.disk_usage(os.getcwd())
    free_gb = free / (1024**3)
    if free_gb < 5:
        warnings.append(f"Low disk space: {free_gb:.1f} GB free. Experiments may require 5-10 GB.")
        print(f"  ⚠ Free space: {free_gb:.1f} GB (recommend 10+ GB)")
    else:
        print(f"  ✓ Free space: {free_gb:.1f} GB")
        checks_passed += 1
except:
    warnings.append("Could not check disk space")
    print(f"  ⚠ Could not verify disk space")

# Summary
print("\n" + "="*80)
print("VERIFICATION SUMMARY")
print("="*80)
print(f"\nPassed: {checks_passed}/{total_checks} checks")

if errors:
    print(f"\n❌ ERRORS ({len(errors)}):")
    for i, err in enumerate(errors, 1):
        print(f"  {i}. {err}")

if warnings:
    print(f"\n⚠️  WARNINGS ({len(warnings)}):")
    for i, warn in enumerate(warnings, 1):
        print(f"  {i}. {warn}")

print("\n" + "="*80)

if errors:
    print("❌ VERIFICATION FAILED")
    print("Please fix the errors above before running experiments.")
    print("="*80)
    sys.exit(1)
elif warnings:
    print("⚠️  VERIFICATION PASSED WITH WARNINGS")
    print("You can proceed, but review the warnings above.")
    print("="*80)
    sys.exit(0)
else:
    print("✅ VERIFICATION PASSED")
    print("All checks successful! Ready to run experiments.")
    print("\nNext step: python run_all_experiments.py")
    print("="*80)
    sys.exit(0)
