# 💊 adrModel — Multi-Label Adverse Drug Reaction Prediction

> ### ⚠️ Status: incomplete — design and pipeline only
>
> The data pipeline and model architecture are implemented, but **a full training run was never
> completed** — the corpus outgrew the hardware I had available. There are no trained weights and
> no published metrics in this repository.
>
> I am keeping it public as a record of the data-engineering and modelling design, not as a working
> model. Everything below describes **what the pipeline does when run**, not results I have measured.

Predicting which **adverse drug reactions** a compound is likely to cause, by fusing three very
different kinds of evidence: the molecule's chemical structure, curated pharmacovigilance
databases, and free-text patient reviews.

A multi-label PyTorch pipeline over 16 data assets, with a self-contained Colab script for GPU
training.

---

## 🧪 The problem

A single drug can cause many side effects at once, so this is **multi-label**, not multi-class —
each compound maps to a set of reactions rather than one. The label space is also badly imbalanced:
common reactions like nausea appear constantly, while serious rare ones barely appear at all. A
model optimized naively will learn to predict the common labels and ignore exactly the ones that
matter most.

---

## 🧬 Data sources

| Source | What it contributes |
|---|---|
| **SIDER** | Curated drug → side-effect relationships from drug labels |
| **ChEMBL** | Bioactivity and chemical property data |
| **Drugs.com** | Free-text patient reviews, as a real-world signal |
| **SMILES structures** | The molecule itself, via RDKit fingerprints |
| **Auto-ingested directories** | 11 supporting folders harvested for drug/ADR mention pairs |

The loader normalizes drug names across sources (spelling, casing, salt forms) so the same compound
lines up across databases — the unglamorous part that determines whether any of this works.

---

## 🏗️ Pipeline

```
 SIDER ──┐
 ChEMBL ─┤
Drugs.com┤──▶ normalize_name ──▶ build_feature_table ──┐
 SMILES ─┤      (align drugs across sources)           │
 11 dirs ┘                                             │
                                                       ▼
   RDKit fingerprints ───────────┐              StandardScaler
   SentenceTransformer embeddings┤──────────────────▶ │
   Tabular / numeric features ───┘                    ▼
                                              MultiLabelNet
                                        (Linear → BatchNorm →
                                         Dropout, ×3 blocks)
                                                       │
                                        BCEWithLogitsLoss
                                     + per-label pos_weight
                                                       │
                                                       ▼
                                   micro/macro F1 · AUROC · AUPR
```

### Design notes

**Three feature families, one table.** Chemical structure (RDKit fingerprints from SMILES),
semantic text (SentenceTransformer embeddings of reviews and descriptions) and plain tabular
features are concatenated into a single scaled feature matrix.

**Class imbalance is handled at the loss.** `compute_pos_weights` derives a per-label positive
weight that feeds `BCEWithLogitsLoss`, so rare reactions are not drowned out by common ones.

**The metrics match the problem.** Accuracy is meaningless on imbalanced multi-label data — predict
all zeros and you score well. The pipeline reports **micro and macro F1, AUROC and AUPR** instead,
and macro-averaging is what reveals whether rare labels are actually being learned.

**Validation logits are saved.** `validation_outputs.npz` keeps raw predictions so decision
thresholds can be tuned per label after training, rather than defaulting to 0.5 everywhere.

---

## 🛠️ Stack

`PyTorch` · `sentence-transformers` · `RDKit` · `scikit-learn` · `pandas` · `NumPy` · `joblib` · `tqdm`

---

## 🚀 Training (Google Colab)

The corpus is too large for most local machines, so the pipeline targets Colab GPUs.

```bash
!pip install -r /content/adrReports/requirements_colab.txt

!python /content/adrReports/colab_pipeline/train_all_data_model.py \
    --data-root /content/adrReports \
    --output-dir /content/adr_model_artifacts \
    --epochs 25 --batch-size 256 --max-auto-files 40
```

CUDA is detected automatically, with a CPU fallback for small test runs.
See [`colab_pipeline/COLAB_SETUP.md`](colab_pipeline/COLAB_SETUP.md) for full setup.

### Artifacts produced

| File | Contents |
|---|---|
| `adr_multilabel_model.pt` | Trained PyTorch weights |
| `adr_preprocessor.pkl` | Scaler, label list, encoder name, ingestion metadata |
| `metrics.json` | Micro/macro F1, AUROC, AUPR, best validation loss |
| `validation_outputs.npz` | Validation logits, for threshold tuning |

---

## 📁 Structure

```
adrModel/
├── colab_pipeline/
│   ├── train_all_data_model.py   # end-to-end training pipeline (~790 lines)
│   ├── download_datasets.py      # dataset retrieval
│   ├── prepare_upload_bundle.py  # packaging for Colab
│   └── COLAB_SETUP.md            # detailed setup
└── requirements_colab.txt
```

---

## ⚠️ Scope

A research and learning project built on public datasets. **Not validated for clinical use** and
not a substitute for pharmacological review.

---

## 🗺️ To finish this

In rough order:

- [ ] **Complete one training run.** Reduce scope first — a subset of labels and one or two data
      sources — so a run fits in a free Colab session instead of needing the full corpus.
- [ ] Publish the resulting `metrics.json` in this README
- [ ] Per-label threshold tuning from the saved validation logits
- [ ] Ablation: how much does each data source actually contribute?
- [ ] Inference script for single-compound queries

**Lesson learned:** I designed the pipeline for the whole corpus before checking it could train on
hardware I actually had. Starting with a deliberately small slice and scaling up would have given
me a working baseline months earlier.

---

## 👨‍💻 Author

**Dileep Modalavalasa**
[GitHub](https://github.com/Dileep-3dev) · [LinkedIn](https://www.linkedin.com/in/dileep-modalavalasa-7b3b24343/)
