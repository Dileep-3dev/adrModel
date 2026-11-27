# 💊 adrModel — Multi-Label Adverse Drug Reaction Prediction

Predicting which of **80 adverse drug reactions** a drug is likely to cause, as a multi-label
problem, with a trained LightGBM + XGBoost ensemble and a Streamlit interface for single and batch
prediction.

This repository holds **two pipelines at different stages of completion**, and it is worth being
clear about which is which.

| | Status | Input | Result |
|---|---|---|---|
| **`train_all.py`** — name-based ensemble | ✅ **trained, evaluated** | drug name | AUROC 0.754 |
| **`colab_pipeline/`** — multi-source fusion | ⚠️ design only, never trained | SMILES + text + tabular | no results |

---

## ✅ The trained model

A one-vs-rest ensemble over 80 ADR labels, trained December 2025.

### Measured results

| Metric | Value |
|---|---|
| **AUROC (micro)** | **0.7544** |
| F1 (micro) | 0.3710 |
| F1 (macro) | 0.3424 |
| AUPR (micro) | 0.3221 |

Per-label F1 ranges from 0.148 to 0.575, median 0.339. The best-predicted reactions are the
common ones:

| ADR | F1 |
|---|---|
| nausea | 0.575 |
| rash | 0.558 |
| vomiting | 0.557 |
| headache | 0.550 |
| dizziness | 0.537 |

**How to read these numbers.** An F1 near 0.37 looks low in isolation, but this is 80-label
multi-label classification where most labels are rare, and F1 is unforgiving in that setting. The
AUROC of 0.754 is the more informative figure: the model ranks drugs by reaction risk
substantially better than chance. It is a modest, honest result — not a strong one, and not a
failure.

### Architecture

```
drug name
   │
   ├─▶ TF-IDF word n-grams (1-2)      7,231 features
   ├─▶ TF-IDF char n-grams (3-5)     10,000 features   char_wb
   ├─▶ length features                name length, token count
   │
   ├─▶ one-vs-rest: 80 independent binary classifiers
   │     ├─ LightGBM   weight 0.55
   │     └─ XGBoost    weight 0.45
   │
   ├─▶ per-label decision thresholds, tuned rather than left at 0.5
   │
   └─▶ 80 independent ADR probabilities
```

Trained with 3-fold validation, up to 1,200 boosting rounds, early stopping at 100.

### Why a drug's *name* predicts its side effects

This is the part worth understanding. Drug naming is not arbitrary — international stems encode
pharmacological class:

| Stem | Class | Example |
|---|---|---|
| `-olol` | beta blockers | propranolol |
| `-pril` | ACE inhibitors | lisinopril |
| `-statin` | HMG-CoA reductase inhibitors | atorvastatin |
| `-azepam` | benzodiazepines | diazepam |

Character n-grams pick up exactly these substrings, so the model is really learning *drug class →
typical reactions*. That explains both why it works at all and why it plateaus: it cannot
distinguish two drugs in the same class, and it knows nothing about dose, chemistry or patient.

**It is a naming-convention model, not a pharmacological one.** Treat the output as a prior, never
as a prediction about a specific patient.

---

## ⚠️ The unfinished pipeline

`colab_pipeline/train_all_data_model.py` is a more ambitious design: fuse SIDER, ChEMBL,
Drugs.com patient reviews and RDKit molecular fingerprints across 16 data assets, encode free text
with SentenceTransformers, and train a multi-label PyTorch network with per-label positive
weighting.

**It was never trained to completion.** The full corpus outgrew the hardware available, so there
are no weights and no metrics from it. The code is kept because the data-engineering design is the
useful part, but nothing in this README's results section comes from it.

If you are picking this up: start with one data source and a subset of labels so a run fits in a
free Colab session, get a baseline, and scale from there. Designing for the whole corpus before
checking it could train was the mistake.

---

## 🛠️ Stack

`scikit-learn` · `LightGBM` · `XGBoost` · `CatBoost` · `Streamlit` · `SHAP` · `pandas` · `NumPy`

---

## 🚀 Running it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app does single and batch prediction, shows top-k probabilities, visualises ensemble weights
and per-label thresholds, and exposes per-label feature importances.

**The trained bundle is not in this repository** — `ovr_ensemble_bundle.joblib` is 269 MB, far
over GitHub's limits. Rebuild it with:

```bash
python train_all.py
```

`models/training_metrics.json` *is* committed, so the numbers above are verifiable without
retraining.

---

## 📁 Structure

```
├── app.py                      Streamlit UI (prediction + SHAP insights)
├── train_all.py                trains the ensemble that produced the results above
├── run_all_experiments.py      experiment driver
├── config/                     paths and parameters
├── experiments/                ablation, baselines, temporal split, evaluation
├── tools/                      dataset building, calibration, bundle evaluation
├── models/
│   └── training_metrics.json   committed; the bundle itself is too large
└── colab_pipeline/             the unfinished multi-source design
```

---

## ⚠️ Scope

A student research project on public datasets. **Not a medical device**, not clinically validated,
and not a basis for any decision about medication. Adverse reactions depend on dose, interactions
and individual patient factors that this model does not see.

---

## 👨‍💻 Author

**Dileep Modalavalasa**
[GitHub](https://github.com/Dileep-3dev) · [LinkedIn](https://www.linkedin.com/in/dileep-modalavalasa-7b3b24343/)
