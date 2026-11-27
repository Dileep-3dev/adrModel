"""
Streamlit UI for ADR predictions and model insights.

Features:
- Single or Batch prediction modes
- View positives and top-k probabilities
- Visualize ensemble weights and label thresholds
- Explore per-label feature importances (LightGBM/XGBoost) with feature names

Run:
  streamlit run app.py
"""
from __future__ import annotations

import io
import os
import sys
from typing import Any, Dict, List, Tuple
import difflib

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Drawn before the remaining imports: joblib, plotly, scipy and pandas take
# tens of seconds to import on a cold start, and Streamlit cannot render
# anything until the script reaches its first command - so without this the
# page stays blank and looks broken.
st.set_page_config(page_title="ADR Predictor", page_icon="💊", layout="wide")
st.title("💊 Adverse Drug Reaction Predictor")
_boot_status = st.empty()
_boot_status.info("Loading libraries and model - the first run takes a few moments...")
from scipy.sparse import hstack, csr_matrix
from textwrap import shorten
from urllib.parse import quote
import requests

# Optional plotting
import plotly.express as px
import plotly.graph_objects as pgo
import math

try:
    import shap  # type: ignore
except Exception:
    shap = None


# ---------------------------
# Utilities (shared with CLI)
# ---------------------------
def _xgb_predict(m, dmat):
    try:
        import xgboost as xgb  # noqa: F401
    except Exception as e:
        raise RuntimeError("xgboost not installed.") from e
    bi = getattr(m, "best_iteration", None)
    return m.predict(dmat) if bi is None else m.predict(dmat, iteration_range=(0, int(bi) + 1))


def _predict_probs(models_pack: List[list], X) -> np.ndarray:
    try:
        import lightgbm as lgb  # noqa: F401
        import xgboost as xgb
    except Exception:
        pass
    probs = []
    for per_models in models_pack:
        if not per_models:
            probs.append(np.zeros(X.shape[0]))
            continue
        first = per_models[0]
        is_lgb = first.__class__.__module__.startswith("lightgbm.")
        if is_lgb:
            fold_ps = [m.predict(X, num_iteration=m.best_iteration) for m in per_models]
        else:
            import xgboost as xgb
            dX = xgb.DMatrix(X)
            fold_ps = [_xgb_predict(m, dX) for m in per_models]
        probs.append(np.mean(fold_ps, axis=0))
    return np.vstack(probs).T


def _make_features(texts: List[str], v_word, v_char):
    texts = ["" if t is None else str(t) for t in texts]
    Xw = v_word.transform(texts)
    Xc = v_char.transform(texts)
    Xn = csr_matrix(np.c_[list(map(len, texts)), [len(s.split()) for s in texts]])
    return hstack([Xw, Xc, Xn]).tocsr()


def _get_feature_names(v_word, v_char) -> List[str]:
    # Combined feature order matches hstack([Xw, Xc, Xn])
    try:
        fw = list(v_word.get_feature_names_out())
    except Exception:
        fw = list(v_word.get_feature_names())
    try:
        fc = list(v_char.get_feature_names_out())
    except Exception:
        fc = list(v_char.get_feature_names())
    # Add clear prefixes and full words (avoid acronyms)
    fw = [f"word:{t}" for t in fw]
    fc = [f"character:{t}" for t in fc]
    return fw + fc + ["numeric:length", "numeric:word_count"]


def _feature_lengths(v_word, v_char) -> Tuple[int, int]:
    try:
        lw = len(v_word.get_feature_names_out())
    except Exception:
        lw = len(v_word.get_feature_names())
    try:
        lc = len(v_char.get_feature_names_out())
    except Exception:
        lc = len(v_char.get_feature_names())
    return lw, lc


def _bin_calibration(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> Dict[str, np.ndarray]:
    # y_true and y_prob are 1D vectors across samples
    y_true = np.asarray(y_true).astype(float)
    y_prob = np.asarray(y_prob).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins) - 1
    # clip edge case where prob==1.0
    bin_ids = np.clip(bin_ids, 0, n_bins - 1)
    acc = np.zeros(n_bins)
    conf = np.zeros(n_bins)
    cnt = np.zeros(n_bins)
    for b in range(n_bins):
        m = bin_ids == b
        if np.any(m):
            acc[b] = np.mean(y_true[m])
            conf[b] = np.mean(y_prob[m])
            cnt[b] = np.sum(m)
        else:
            acc[b] = np.nan
            conf[b] = (bins[b] + bins[b + 1]) / 2.0
            cnt[b] = 0
    # Expected Calibration Error (ECE)
    valid = cnt > 0
    w = cnt[valid] / np.maximum(cnt[valid].sum(), 1.0)
    ece = float(np.sum(w * np.abs(acc[valid] - conf[valid]))) if np.any(valid) else float('nan')
    return {"bins": bins, "acc": acc, "conf": conf, "count": cnt, "ece": ece}


def _mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict[str, float]:
    """McNemar's test for paired model comparison. Returns statistic and p-value."""
    # Contingency table: n01 = A wrong, B correct; n10 = A correct, B wrong
    correct_a = (pred_a == y_true)
    correct_b = (pred_b == y_true)
    n01 = np.sum((~correct_a) & correct_b)
    n10 = np.sum(correct_a & (~correct_b))
    # McNemar statistic with continuity correction
    if n01 + n10 == 0:
        return {"statistic": 0.0, "p_value": 1.0}
    stat = (abs(n01 - n10) - 1.0) ** 2 / (n01 + n10)
    # Chi-squared with 1 df
    from scipy.stats import chi2
    p_val = 1.0 - chi2.cdf(stat, df=1)
    return {"statistic": float(stat), "p_value": float(p_val)}


def _bootstrap_ci(data: np.ndarray, metric_fn, n_boot: int = 1000, alpha: float = 0.05) -> Tuple[float, float, float]:
    """Bootstrap confidence interval for a metric function. Returns (mean, lower, upper)."""
    np.random.seed(42)
    boot_stats = []
    n = len(data)
    for _ in range(n_boot):
        sample = np.random.choice(data, size=n, replace=True)
        boot_stats.append(metric_fn(sample))
    boot_stats = np.array(boot_stats)
    mean_val = np.mean(boot_stats)
    lower = np.percentile(boot_stats, 100 * alpha / 2)
    upper = np.percentile(boot_stats, 100 * (1 - alpha / 2))
    return float(mean_val), float(lower), float(upper)


def _brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Brier score: mean squared error between probabilities and binary outcomes."""
    return float(np.mean((y_prob - y_true) ** 2))


def _uncertainty_entropy(probs: np.ndarray) -> np.ndarray:
    """Shannon entropy of prediction probabilities (higher = more uncertain)."""
    p = np.clip(probs, 1e-10, 1 - 1e-10)
    return -p * np.log2(p) - (1 - p) * np.log2(1 - p)


def _uncertainty_margin(probs: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Distance from decision boundary (lower = more uncertain)."""
    return np.abs(probs - threshold)


def _ensure_dense_row(X):
    try:
        import scipy.sparse as sp
        if sp.issparse(X):
            return X.toarray()
    except Exception:
        pass
    return np.asarray(X)


@st.cache_data(show_spinner=False)
def fetch_structure_image(drug_name: str, timeout: float = 5.0) -> bytes | None:
    name = str(drug_name).strip()
    if not name:
        return None
    # Try PubChem by name (2D PNG)
    try:
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{quote(name)}/PNG?record_type=2d&image_size=large"
        r = requests.get(url, timeout=timeout)
        if r.status_code == 200 and r.content:
            return r.content
    except Exception:
        pass
    # Fallback: NIH Cactus chemical resolver
    try:
        url = f"https://cactus.nci.nih.gov/chemical/structure/{quote(name)}/image?format=png"
        r = requests.get(url, timeout=timeout)
        if r.status_code == 200 and r.content:
            return r.content
    except Exception:
        pass
    return None


@st.cache_resource(show_spinner=False)
def load_bundle(path: str) -> Dict[str, Any]:
    bundle = joblib.load(path)
    return bundle


def predict_texts(bundle: Dict[str, Any], texts: List[str], top_k: int = 5):
    v_word, v_char = bundle["vectorizer_word"], bundle["vectorizer_char"]
    label_cols = bundle["label_cols"]
    models: Dict[str, list] = bundle["models"]
    weights: Dict[str, float] = bundle.get("ensemble_weights", {})
    ens_thr = np.array(bundle.get("ensemble_thresholds", [0.5] * len(label_cols)))

    X = _make_features(texts, v_word, v_char)
    P_ens = None
    for name, per in models.items():
        P = _predict_probs(per, X)
        w = float(weights.get(name, 1.0 / max(len(models), 1)))
        P_ens = P * w if P_ens is None else P_ens + P * w

    preds = (P_ens >= ens_thr).astype(int)
    nice_labels = [c.replace("label_", "") for c in label_cols]
    outputs = []
    for i, txt in enumerate(texts):
        top_idx = np.argsort(P_ens[i])[-top_k:][::-1]
        outputs.append({
            "text": txt,
            "positives": [nice_labels[j] for j in np.where(preds[i] == 1)[0]],
            "top_k": [(nice_labels[j], float(P_ens[i, j]), float(ens_thr[j])) for j in top_idx],
            "probs": P_ens[i].tolist(),
        })
    return outputs, nice_labels, ens_thr


def get_label_importance(bundle: Dict[str, Any], label_idx: int, top_n: int = 30) -> Tuple[pd.DataFrame, List[str]]:
    """Aggregate feature importances for a given label across folds and models.
    Returns a dataframe sorted by importance and the corresponding feature names list.
    """
    v_word, v_char = bundle["vectorizer_word"], bundle["vectorizer_char"]
    feat_names = _get_feature_names(v_word, v_char)
    P = len(feat_names)

    models: Dict[str, list] = bundle["models"]
    weights: Dict[str, float] = bundle.get("ensemble_weights", {})

    agg = np.zeros(P, dtype=float)
    for mname, per_label_models in models.items():
        # per_label_models is list per label; each entry is list of fold models
        per_folds = per_label_models[label_idx] if label_idx < len(per_label_models) else []
        if not per_folds:
            continue
        w = float(weights.get(mname, 1.0 / max(len(models), 1)))

        # compute mean importance over folds
        fold_importances = []
        for mdl in per_folds:
            mod_path = mdl.__class__.__module__
            if mod_path.startswith("lightgbm."):
                try:
                    imp = np.array(mdl.feature_importance(importance_type="gain"), dtype=float)
                except Exception:
                    imp = np.array(mdl.feature_importance(), dtype=float)
                # LightGBM sometimes stores feature count; ensure length matches
                if len(imp) != P:
                    # pad or trim
                    if len(imp) < P:
                        imp = np.pad(imp, (0, P - len(imp)))
                    else:
                        imp = imp[:P]
            else:
                # XGBoost booster: get_score returns dict of feature index -> importance
                try:
                    fmap = mdl.get_score(importance_type="gain")
                except Exception:
                    fmap = {}
                imp = np.zeros(P, dtype=float)
                for k, v in fmap.items():
                    # keys like 'f123'
                    try:
                        idx = int(k[1:])
                    except Exception:
                        continue
                    if 0 <= idx < P:
                        imp[idx] = float(v)
            fold_importances.append(imp)
        if fold_importances:
            mimp = np.mean(fold_importances, axis=0)
            agg += w * mimp

    # prepare dataframe
    df = pd.DataFrame({"feature": feat_names, "importance": agg})
    df = df.sort_values("importance", ascending=False).head(top_n)
    return df, feat_names


# ---------------------------
# Trained drugs helpers
# ---------------------------
def canonicalize(s: str) -> str:
    return " ".join(str(s).strip().split()).lower() if s is not None else ""


@st.cache_data(show_spinner=False)
def load_trained_set(path_csv: str, text_col_fallback: str = "drug_name") -> Tuple[set, Dict[str, str]]:
    """Load set of canonical drug names and map to representative display names.
    Tries results/trained_drugs.csv; falls back to data/formatted_training_data.csv.
    """
    can_set = set()
    can2rep: Dict[str, str] = {}
    # Preferred source
    if os.path.exists(path_csv):
        try:
            df_td = pd.read_csv(path_csv)
            if {"drug_name_canonical", "drug_name"}.issubset(df_td.columns):
                for _, r in df_td.iterrows():
                    c = str(r["drug_name_canonical"]) if pd.notna(r["drug_name_canonical"]) else ""
                    d = str(r["drug_name"]) if pd.notna(r["drug_name"]) else ""
                    if c:
                        can_set.add(c)
                        can2rep.setdefault(c, d)
                return can_set, can2rep
        except Exception:
            pass
    # Fallback
    fallback = os.path.join("data", "formatted_training_data.csv")
    if os.path.exists(fallback):
        try:
            df_tr = pd.read_csv(fallback)
            if text_col_fallback in df_tr.columns:
                for v in df_tr[text_col_fallback].astype(str).fillna(""):
                    c = canonicalize(v)
                    if c:
                        can_set.add(c)
                        can2rep.setdefault(c, v)
        except Exception:
            pass
    return can_set, can2rep


def best_match(q: str, candidates: List[str]) -> Tuple[str, float]:
    q_c = canonicalize(q)
    best = ("", 0.0)
    for c in candidates:
        try:
            s = difflib.SequenceMatcher(None, q_c, canonicalize(c)).ratio()
        except Exception:
            s = 0.0
        if s > best[1]:
            best = (c, s)
    return best


# ---------------------------
# Streamlit UI
# ---------------------------
# Page config and title are set at the top, before the slow imports.
_boot_status.empty()

# Global styling to make UI more readable and attractive
st.markdown(
    """
    <style>
      html, body, [class*="css"], .stMarkdown p { font-size: 1.05rem; }
      h1, h2, h3 { color: #0F766E; }
      .stAlert { border-left: 0.35rem solid #0EA5E9; }
      .stButton>button { background: linear-gradient(90deg, #0EA5E9 0%, #7C3AED 100%); color: white; border: 0; }
      .stDownloadButton>button { background: linear-gradient(90deg, #10B981 0%, #3B82F6 100%); color: white; border: 0; }
      .stRadio>div>label { font-weight: 600; }
      .stSelectbox label, .stSlider label { font-weight: 600; }

            /* Cursor affordances for interactive controls */
            .stButton>button,
            .stDownloadButton>button,
            button,
            [role="button"],
            input[type="checkbox"],
            input[type="radio"],
            label[for] { cursor: pointer; }

            /* Select/Multiselect dropdowns */
            .stSelectbox [role="combobox"],
            .stMultiSelect [role="combobox"],
            .stSelectbox [role="option"],
            .stMultiSelect [role="option"],
            [role="listbox"] [role="option"] { cursor: pointer; }

            /* Slider handles */
            .stSlider [role="slider"],
            [role="slider"] { cursor: grab; }
            .stSlider [role="slider"]:active,
            [role="slider"]:active { cursor: grabbing; }

            /* Tabs */
            .stTabs [role="tab"],
            [data-baseweb="tab"] { cursor: pointer; }

            /* File uploader */
            [data-testid="stFileUploaderDropzone"],
            .stFileUploaderDropzone,
            .stFileUploader label { cursor: pointer; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.title("ADR Predictor")

# Discover all models in models directory
models_dir = os.path.join("models")
bundle_map: Dict[str, str] = {}
if os.path.isdir(models_dir):
    for fn in os.listdir(models_dir):
        if fn.lower().endswith((".joblib", ".pkl")):
            bundle_map[fn] = os.path.join(models_dir, fn)

if not bundle_map:
    # Fallback presumed default
    bundle_map["ovr_ensemble_bundle.joblib"] = os.path.join(models_dir, "ovr_ensemble_bundle.joblib")

# Show model selector if multiple models available
if len(bundle_map) > 1:
    model_name = st.sidebar.selectbox(
        "Model",
        sorted(bundle_map.keys()),
        index=sorted(bundle_map.keys()).index("ovr_ensemble_bundle.joblib") if "ovr_ensemble_bundle.joblib" in bundle_map else 0,
        help="Select a model to use for predictions. Switch between models to compare performance and versatility."
    )
else:
    # Auto-select single model
    model_name = next(iter(bundle_map.keys()))
    st.sidebar.info(f"Using: {model_name}")

# Keep Top-K and chart theme visible
top_k = st.sidebar.slider("Top-K", min_value=1, max_value=20, value=5)
chart_theme_choice = st.sidebar.selectbox("Chart theme", ["Dark", "Light"], index=0)
chart_template = "plotly_dark" if chart_theme_choice == "Dark" else "plotly_white"

# Enable gating features internally (do not show in UI)
restrict_trained = True
auto_correct = True
corr_thr = 0.85
trained_csv_path = os.path.join("results", "trained_drugs.csv")

# Load and validate bundle BEFORE tabs to ensure st.stop() prevents tab execution
bundle_path = bundle_map.get(model_name)
if not bundle_path or not os.path.exists(bundle_path):
    st.error(f"No trained model found for '{model_name}'.")
    st.markdown(
        "The trained bundle is ~269 MB, so it is not committed to this repository. "
        "Rebuild it from the training data with:"
    )
    st.code("python train_all.py", language="bash")
    st.caption(
        "That writes models/ovr_ensemble_bundle.joblib. "
        "Measured results from the reference run are in models/training_metrics.json."
    )
    st.stop()

try:
    bundle = load_bundle(bundle_path)
    # Validate bundle has required keys for compatibility
    required_keys = ["vectorizer_word", "vectorizer_char", "label_cols", "models"]
    missing_keys = [k for k in required_keys if k not in bundle]
    if missing_keys:
        st.error(f"⚠️ Model '{model_name}' is incompatible. Missing keys: {missing_keys}.")
        st.info("""To make this model compatible:
        1. Use `tools/wrap_models.py` to wrap it into the required bundle structure
        2. Or remove it from the models folder
        3. Compatible models need: vectorizer_word, vectorizer_char, label_cols, models""")
        st.stop()
    st.sidebar.success(f"✓ Loaded: {model_name} ({len(bundle['label_cols'])} labels)")
except Exception as e:
    st.error(f"Failed to load model '{model_name}': {e}")
    st.stop()

# Small helpers for nicer rendering
def _badges(items: List[str]) -> str:
    if not items:
        return "<span style='opacity:0.7;'>None</span>"
    colors = ["#7C3AED", "#0EA5E9", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6", "#14B8A6"]
    spans = []
    for i, it in enumerate(items):
        c = colors[i % len(colors)]
        spans.append(
            f"<span style='display:inline-block;margin:2px 6px 2px 0;padding:4px 8px;border-radius:12px;background:{c}22;color:{c};border:1px solid {c}55;font-weight:600;'>"
            + (shorten(it, width=40, placeholder='…')) + "</span>"
        )
    return "".join(spans)

def _styled_table(df: pd.DataFrame, theme_dark: bool = True, fmt: Dict[str, str] | None = None) -> str:
    fmt = fmt or {}
    try:
        sty = df.style
        if fmt:
            sty = sty.format(fmt)
        # gradient for prob/threshold/delta if present
        for col in [c for c in ["prob", "threshold", "delta"] if c in df.columns]:
            cmap = "BuGn" if col != "delta" else "RdYlGn"
            sty = sty.background_gradient(subset=[col], cmap=cmap)
        # nice bar on prob if present
        if "prob" in df.columns:
            sty = sty.bar(subset=["prob"], color="#7C3AED")
        # set precision
        sty = sty.set_properties(**{"font-size": "0.95rem"})
        # table styles for dark vs light
        table_bg = "#0F172A" if theme_dark else "#FFFFFF"
        text_c = "#E5E7EB" if theme_dark else "#111827"
        sty = sty.set_table_styles([
            {"selector": "th", "props": [("background-color", table_bg), ("color", text_c), ("font-weight", "700")]} ,
            {"selector": "td", "props": [("background-color", table_bg), ("color", text_c)]},
        ])
        return sty.to_html()
    except Exception:
        # fallback: simple HTML
        return df.to_html(index=False)

tab_pred, tab_viz, tab_explain, tab_compare = st.tabs(["🔮 Predict", "📊 Visualize", "🧠 Explain", "⚖️ Compare"])

# Store available models for comparison
all_bundles = {}
for mname, mpath in bundle_map.items():
    if os.path.exists(mpath):
        try:
            bndl = load_bundle(mpath)
            required = ["vectorizer_word", "vectorizer_char", "label_cols", "models"]
            if all(k in bndl for k in required):
                all_bundles[mname] = bndl
        except Exception:
            pass

with tab_pred:
    st.header("Run Predictions")
    mode = st.radio("Mode", ["Single", "Batch"], horizontal=True)

    if mode == "Single":
        txt = st.text_area("Enter one or more drug texts (one per line)", height=120)
        btn_predict = st.button("Predict")
        if btn_predict and txt.strip():
            texts = [t for t in [s.strip() for s in txt.splitlines()] if t]
            # Apply gating and optional auto-correct
            if restrict_trained:
                can_set, can2rep = load_trained_set(trained_csv_path)
                cand_list = list(can2rep.values())
                texts2: List[str] = []
                corrected_msgs: List[str] = []
                skipped = 0
                for t in texts:
                    if canonicalize(t) in can_set:
                        texts2.append(t)
                        continue
                    if auto_correct and cand_list:
                        bm, score = best_match(t, cand_list)
                        if score >= corr_thr:
                            texts2.append(bm)
                            corrected_msgs.append(f"Corrected '{t}' → '{bm}' (score {score:.2f})")
                            continue
                    skipped += 1
                if corrected_msgs:
                    for msg in corrected_msgs[:5]:
                        st.info(msg)
                    if len(corrected_msgs) > 5:
                        st.info(f"… and {len(corrected_msgs)-5} more corrections")
                if skipped:
                    st.warning(f"Skipped {skipped} input(s) not in trained drug list.")
                texts = texts2

            outputs, labels, thr = predict_texts(bundle, texts, top_k=top_k)
            for i, out in enumerate(outputs):
                st.subheader(f"Sample {i+1}: {out['text']}")
                # Chemical structure (best-effort)
                img = fetch_structure_image(out["text"]) if out["text"] else None
                if img:
                    st.image(img, caption="Structure (PubChem/Cactus)", use_container_width=False)
                st.markdown("**Positives:** ", unsafe_allow_html=True)
                st.markdown(_badges(out["positives"]), unsafe_allow_html=True)

                # Uncertainty metrics (entropy) and margin
                probs = np.array(out["probs"])  # ensemble probabilities per label
                p_sorted = np.sort(probs)[::-1]
                entropy = -np.sum(np.clip(probs, 1e-12, 1-1e-12) * np.log(np.clip(probs, 1e-12, 1-1e-12))) / math.log(len(probs)) if len(probs) > 1 else 0.0
                margin = float(p_sorted[0] - p_sorted[1]) if len(p_sorted) > 1 else float(p_sorted[0])
                st.caption(f"Uncertainty — normalized entropy: {entropy:.3f}, top-2 margin: {margin:.3f}")

                # Probabilities bar chart
                probs = out["probs"]
                df_plot = pd.DataFrame({"label": labels, "prob": probs, "threshold": thr})
                df_top = df_plot.sort_values("prob", ascending=False).head(max(10, top_k))
                fig = px.bar(
                    df_top,
                    x="label",
                    y="prob",
                    color="prob",
                    color_continuous_scale="Spectral",
                    title="Top probabilities",
                )
                fig.add_scatter(x=df_top["label"], y=df_top["threshold"], mode="lines+markers", name="threshold")
                fig.update_layout(template=chart_template, font_size=14, xaxis_tickangle=-30)
                st.plotly_chart(fig, use_container_width=True)

                # Lollipop chart for delta vs threshold
                df_topk_delta = df_top.copy()
                df_topk_delta["delta"] = df_topk_delta["prob"] - df_topk_delta["threshold"]
                fig_delta = pgo.Figure()
                for _, r in df_topk_delta.iterrows():
                    fig_delta.add_trace(pgo.Scatter(x=[r["label"], r["label"]], y=[r["threshold"], r["prob"]], mode="lines", line=dict(color="#94A3B8")))
                fig_delta.add_trace(pgo.Scatter(x=df_topk_delta["label"], y=df_topk_delta["prob"], mode="markers", marker=dict(size=10, color=(df_topk_delta["delta"]>0).map({True:'#10B981', False:'#EF4444'}))))
                fig_delta.update_layout(template=chart_template, font_size=14, title="Delta vs threshold (lollipop)", xaxis_tickangle=-30, yaxis_title="Probability")
                st.plotly_chart(fig_delta, use_container_width=True)

                # Table of top-k
                df_topk = pd.DataFrame(out["top_k"], columns=["label", "prob", "threshold"]).copy()
                df_topk["delta"] = df_topk["prob"] - df_topk["threshold"]
                html = _styled_table(
                    df_topk,
                    theme_dark=(chart_template == "plotly_dark"),
                    fmt={"prob": "{:.3f}", "threshold": "{:.3f}", "delta": "{:+.3f}"},
                )
                st.markdown(html, unsafe_allow_html=True)

                # Per-model comparison (if model family outputs are available)
                try:
                    models: Dict[str, list] = bundle.get("models", {})
                    weights: Dict[str, float] = bundle.get("ensemble_weights", {})
                    v_word, v_char = bundle["vectorizer_word"], bundle["vectorizer_char"]
                    X = _make_features([out["text"]], v_word, v_char)
                    fam_rows = []
                    for name, per in models.items():
                        P = _predict_probs(per, X)
                        w = float(weights.get(name, 1.0 / max(len(models), 1)))
                        fam_rows.append((name, P[0]))
                    if fam_rows:
                        # Show top-K labels across families
                        top_idx = np.argsort(out["probs"])[-max(5, top_k):][::-1]
                        data = []
                        for fam, vec in fam_rows:
                            for j in top_idx:
                                data.append({"model": fam, "label": labels[j], "prob": float(vec[j])})
                        df_cmp = pd.DataFrame(data)
                        fig_cmp = px.bar(df_cmp, x="label", y="prob", color="model", barmode="group", title="Per-model probabilities (top labels)")
                        fig_cmp.update_layout(template=chart_template, font_size=14, xaxis_tickangle=-30)
                        st.plotly_chart(fig_cmp, use_container_width=True)
                except Exception:
                    pass

    else:  # Batch
        st.write("Upload a CSV or point to an existing file. Select the text column and run.")
        up = st.file_uploader("CSV file", type=["csv"]) 
        path = st.text_input("...or path to CSV", os.path.join("data", "formatted_training_data.csv"))
        text_col = st.text_input("Text column name", "drug_name")
        run_batch = st.button("Run batch")

        df = None
        if up is not None:
            try:
                df = pd.read_csv(up)
            except Exception as e:
                st.error(f"Failed to read uploaded CSV: {e}")
        elif run_batch and os.path.exists(path):
            try:
                df = pd.read_csv(path)
            except Exception as e:
                st.error(f"Failed to read CSV at path: {e}")

        if run_batch and df is not None:
            if text_col not in df.columns:
                st.error(f"Column not found in CSV: {text_col}")
            else:
                texts_all = df[text_col].astype(str).tolist()
                # Apply gating and optional auto-correct
                if restrict_trained:
                    can_set, can2rep = load_trained_set(trained_csv_path, text_col_fallback=text_col)
                    cand_list = list(can2rep.values())
                    corrected: Dict[int, Tuple[str, float]] = {}
                    mask_keep = [True] * len(texts_all)
                    for i, t in enumerate(texts_all):
                        if canonicalize(t) in can_set:
                            continue
                        if auto_correct and cand_list:
                            bm, score = best_match(t, cand_list)
                            if score >= corr_thr:
                                corrected[i] = (bm, score)
                                continue
                        mask_keep[i] = False
                else:
                    mask_keep = [True] * len(texts_all)
                    corrected = {}

                # Build texts to score
                texts = [(corrected[i][0] if i in corrected else t) for i, t in enumerate(texts_all) if mask_keep[i] or i in corrected]
                outputs, labels, thr = predict_texts(bundle, texts, top_k=top_k)
                # Build a compact, readable table with top-k split to columns
                rows = []
                it = iter(outputs)
                for i, t in enumerate(texts_all):
                    if mask_keep[i] or i in corrected:
                        r = next(it)
                        status = "ok" if mask_keep[i] and i not in corrected else f"corrected ({corrected[i][1]:.2f})"
                        row = {"text": r["text"], "positives": "; ".join(r["positives"]), "status": status}
                        for j, (lbl, prob, thr_) in enumerate(r["top_k"], start=1):
                            row[f"top{j}_label"] = lbl
                            row[f"top{j}_prob"] = round(prob, 3)
                            row[f"top{j}_thr"] = round(thr_, 3)
                        rows.append(row)
                    else:
                        # unknown -> suggest
                        try:
                            cand = list(can2rep.values())
                            m = difflib.get_close_matches(t, cand, n=1, cutoff=0.6)
                            sugg = m[0] if m else ""
                        except Exception:
                            sugg = ""
                        rows.append({"text": t, "positives": "", "status": f"unknown{(' -> ' + sugg) if sugg else ''}"})
                out_df = pd.DataFrame(rows)
                st.success(f"Processed {len(out_df)} rows (kept={sum(mask_keep)} corrected={len(corrected)} skipped={len(texts_all)-sum(mask_keep)-len(corrected)})")
                preview = out_df.head(100)
                html_prev = _styled_table(preview, theme_dark=(chart_template == "plotly_dark"))
                st.markdown(html_prev, unsafe_allow_html=True)

                # Download
                buff = io.StringIO()
                out_df.to_csv(buff, index=False)
                st.download_button("Download predictions CSV", buff.getvalue(), file_name="predictions.csv", mime="text/csv")

with tab_viz:
    st.header("Model Insights")

    # Ensemble weights
    weights = bundle.get("ensemble_weights", {})
    if weights:
        df_w = pd.DataFrame({"model": list(weights.keys()), "weight": list(map(float, weights.values()))})
    else:
        # assume equal weights if not present
        ms = list(bundle.get("models", {}).keys())
        df_w = pd.DataFrame({"model": ms, "weight": [1.0 / max(len(ms), 1)] * len(ms)})
    st.subheader("Ensemble weights")
    fig_w = px.bar(df_w, x="model", y="weight", color="model", color_discrete_sequence=px.colors.qualitative.Set2)
    fig_w.update_layout(template=chart_template, font_size=14)
    st.plotly_chart(fig_w, use_container_width=True)
    st.dataframe(df_w, use_container_width=True)

    # Thresholds overview
    label_cols = bundle["label_cols"]
    nice_labels = [c.replace("label_", "") for c in label_cols]
    thr = np.array(bundle.get("ensemble_thresholds", [0.5] * len(label_cols)))
    df_thr = pd.DataFrame({"label": nice_labels, "threshold": thr})
    st.subheader("Per-label thresholds")
    fig_t = px.histogram(df_thr, x="threshold", nbins=20, title="Threshold distribution", color_discrete_sequence=["#3B82F6"])
    fig_t.update_layout(template=chart_template, font_size=14)
    st.plotly_chart(fig_t, use_container_width=True)
    thr_tbl = df_thr.sort_values("threshold").reset_index(drop=True)
    html_thr = _styled_table(
        thr_tbl,
        theme_dark=(chart_template == "plotly_dark"),
        fmt={"threshold": "{:.3f}"},
    )
    st.markdown(html_thr, unsafe_allow_html=True)

    # Feature importance per label
    st.subheader("Feature importance (per label)")
    lbl = st.selectbox("Select a label", nice_labels)
    topn = st.slider("Top features", min_value=10, max_value=100, value=30)
    if lbl:
        idx = nice_labels.index(lbl)
        try:
            df_imp, feat_names = get_label_importance(bundle, idx, top_n=topn)
            fig_imp = px.bar(
                df_imp[::-1],
                x="importance",
                y="feature",
                orientation="h",
                color="importance",
                color_continuous_scale="Turbo",
                title=f"Top {len(df_imp)} features: {lbl}",
            )
            fig_imp.update_layout(template=chart_template, font_size=14)
            st.plotly_chart(fig_imp, use_container_width=True)
            html_imp = _styled_table(
                df_imp,
                theme_dark=(chart_template == "plotly_dark"),
                fmt={"importance": "{:.3f}"},
            )
            st.markdown(html_imp, unsafe_allow_html=True)
        except Exception as e:
            st.warning(f"Unable to compute importance for '{lbl}': {e}")

    st.caption("Note: Importances are aggregated across folds and models, weighted by ensemble weights. Features come from TF-IDF (word, char) plus simple numeric features.")

with tab_explain:
    st.header("Explain")

    # Local explanation section
    st.subheader("Local explanation (per text, per label)")
    exp_text = st.text_area("Enter a drug text to explain", height=100, key="exp_text")
    label_cols = bundle["label_cols"]
    nice_labels = [c.replace("label_", "") for c in label_cols]
    lbl_exp = st.selectbox("Label to explain", nice_labels)
    topn_exp = st.slider("Top contributing features", 5, 50, 20, key="topn_exp")
    agg_mode = st.radio("Aggregation mode", ["Fast (one fold)", "Full (all folds)"], horizontal=True, index=0, help="Fast uses one fold per model family. Full averages SHAP contributions across all folds and model families.")
    explain_btn = st.button("Compute explanation")

    def _explain_single(bundle: Dict[str, Any], text: str, label_idx: int, topn: int = 20, full: bool = False):
        if shap is None:
            st.warning("shap is not installed. Add 'shap' to requirements to enable explanations.")
            return None
        v_word, v_char = bundle["vectorizer_word"], bundle["vectorizer_char"]
        feat_names = _get_feature_names(v_word, v_char)
        X = _make_features([text], v_word, v_char)
        Xd = _ensure_dense_row(X)
        models: Dict[str, list] = bundle["models"]
        weights: Dict[str, float] = bundle.get("ensemble_weights", {})
        contrib = np.zeros(X.shape[1], dtype=float)
        total_w = 0.0
        # Aggregate SHAP across model families (and folds if full=True)
        for mname, per_label_models in models.items():
            if label_idx >= len(per_label_models):
                continue
            folds = per_label_models[label_idx]
            if not folds:
                continue
            w = float(weights.get(mname, 1.0 / max(len(models), 1)))
            try:
                if full:
                    svs = []
                    for mdl in folds:
                        exp = shap.TreeExplainer(mdl)
                        sv_raw = exp.shap_values(Xd)
                        if isinstance(sv_raw, list):
                            sv = np.array(sv_raw[-1])[0]
                        else:
                            sv = np.array(sv_raw)[0]
                        svs.append(sv)
                    if svs:
                        sv_mean = np.mean(np.vstack(svs), axis=0)
                        contrib += w * sv_mean
                        total_w += w
                else:
                    mdl = folds[0]
                    exp = shap.TreeExplainer(mdl)
                    sv_raw = exp.shap_values(Xd)
                    if isinstance(sv_raw, list):
                        sv = np.array(sv_raw[-1])[0]
                    else:
                        sv = np.array(sv_raw)[0]
                    contrib += w * sv
                    total_w += w
            except Exception:
                continue
        if total_w == 0:
            return None
        contrib /= max(total_w, 1e-9)
        idx = np.argsort(np.abs(contrib))[-topn:][::-1]
        df = pd.DataFrame({
            "feature": [feat_names[i] if i < len(feat_names) else f"f{i}" for i in idx],
            "contribution": contrib[idx],
            "abs_contribution": np.abs(contrib[idx])
        })
        return df

    if explain_btn and exp_text.strip():
        try:
            idx = nice_labels.index(lbl_exp)
            df_exp = _explain_single(bundle, exp_text.strip(), idx, topn_exp, full=(agg_mode.startswith("Full")))
            if df_exp is None:
                st.info("Explanation unavailable (missing shap or model not supported).")
            else:
                # Mark whether each feature was present in the input (non-zero value)
                lw, lc = _feature_lengths(bundle["vectorizer_word"], bundle["vectorizer_char"])
                Xfull = _make_features([exp_text.strip()], bundle["vectorizer_word"], bundle["vectorizer_char"]).toarray()[0]
                present_flags = []
                for f in df_exp["feature"].tolist():
                    if f.startswith("word:"):
                        # index in word block
                        token = f.split(":",1)[1]
                        try:
                            idx_tok = bundle["vectorizer_word"].vocabulary_.get(token)
                        except Exception:
                            idx_tok = None
                        present_flags.append(bool(idx_tok is not None and Xfull[idx_tok] != 0))
                    elif f.startswith("character:"):
                        token = f.split(":",1)[1]
                        try:
                            idx_tok = bundle["vectorizer_char"].vocabulary_.get(token)
                        except Exception:
                            idx_tok = None
                        j = (lw + idx_tok) if idx_tok is not None else None
                        present_flags.append(bool(j is not None and Xfull[j] != 0))
                    elif f == "numeric:length":
                        present_flags.append(True)
                    elif f == "numeric:word_count":
                        present_flags.append(True)
                    else:
                        present_flags.append(False)
                df_exp = df_exp.copy()
                df_exp["present_in_text"] = present_flags

                fig = px.bar(df_exp[::-1], x="contribution", y="feature", orientation="h", color="abs_contribution", color_continuous_scale="RdBu")
                fig.update_layout(template=chart_template, font_size=14, title=f"Top {len(df_exp)} contributions for '{lbl_exp}'")
                st.plotly_chart(fig, use_container_width=True)
                html_exp = _styled_table(df_exp.drop(columns=["abs_contribution"]).copy(), theme_dark=(chart_template == "plotly_dark"), fmt={"contribution": "{:+.4f}"})
                st.markdown(html_exp, unsafe_allow_html=True)

                # Plain-language summary
                top_pos = df_exp.sort_values("contribution", ascending=False).head(3)["feature"].tolist()
                top_neg = df_exp.sort_values("contribution").head(3)["feature"].tolist()
                st.info(
                    "Explanation summary: the model increased the probability mainly due to "
                    + ", ".join(top_pos)
                    + "; and decreased it due to "
                    + ", ".join(top_neg)
                    + "."
                )
        except Exception as e:
            st.error(f"Explanation failed: {e}")

    # Calibration UI removed per request


with tab_compare:
    st.header("Model Comparison & Analysis")
    
    if len(all_bundles) < 2:
        st.info("Load at least 2 compatible models to enable comparison features.")
        st.markdown("""
        **Why compare models?**
        - Validate ensemble robustness across architectures
        - Identify complementary predictions for meta-learning
        - Statistical significance testing (McNemar's test)
        - Calibration analysis (Brier score, ECE)
        - IEEE-grade metrics for publication
        """)
    else:
        comp_models = list(all_bundles.keys())
        col1, col2 = st.columns(2)
        with col1:
            model_a = st.selectbox("Model A", comp_models, key="comp_a")
        with col2:
            comp_models_b = [m for m in comp_models if m != model_a]
            model_b = st.selectbox("Model B", comp_models_b, key="comp_b") if comp_models_b else None
        
        if model_b:
            st.markdown("---")
            st.subheader("📊 Comparison Modes")
            comp_mode = st.radio("Analysis Type", [
                "Single Prediction Analysis",
                "Statistical Comparison (requires test CSV)",
                "Calibration & Uncertainty Analysis",
                "Label-wise Performance Breakdown"
            ], horizontal=False)
            
            if comp_mode == "Single Prediction Analysis":
                st.markdown("Compare model predictions on a single drug input.")
                comp_text = st.text_area("Drug name or indication", height=80)
                comp_btn = st.button("Compare Models")
                
                if comp_btn and comp_text.strip():
                    bundle_a = all_bundles[model_a]
                    bundle_b = all_bundles[model_b]
                    
                    out_a, labels_a, thr_a = predict_texts(bundle_a, [comp_text.strip()], top_k=top_k)
                    out_b, labels_b, thr_b = predict_texts(bundle_b, [comp_text.strip()], top_k=top_k)
                    
                    probs_a = np.array(out_a[0]["probs"])
                    probs_b = np.array(out_b[0]["probs"])
                    
                    # Agreement analysis
                    preds_a = (probs_a >= thr_a).astype(int)
                    preds_b = (probs_b >= thr_b).astype(int)
                    agreement = np.mean(preds_a == preds_b)
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Agreement", f"{agreement*100:.1f}%")
                    with col2:
                        st.metric("A Positives", f"{preds_a.sum()}")
                    with col3:
                        st.metric("B Positives", f"{preds_b.sum()}")
                    
                    # Probability divergence
                    kl_div = np.mean(probs_a * np.log(probs_a / (probs_b + 1e-10) + 1e-10))
                    st.metric("KL Divergence (A→B)", f"{kl_div:.4f}")
                    
                    # Side-by-side top predictions
                    st.markdown("**Top Predictions Comparison**")
                    df_comp = pd.DataFrame({
                        "Label": labels_a,
                        f"{model_a} Prob": probs_a,
                        f"{model_b} Prob": probs_b,
                        "Delta (A-B)": probs_a - probs_b,
                        f"{model_a} Pred": preds_a,
                        f"{model_b} Pred": preds_b
                    })
                    df_comp = df_comp.sort_values(f"{model_a} Prob", ascending=False).head(20)
                    st.dataframe(df_comp, use_container_width=True)
                    
                    # Scatter plot
                    fig = pgo.Figure()
                    fig.add_trace(pgo.Scatter(
                        x=probs_a, y=probs_b, mode='markers',
                        marker=dict(size=8, color=np.abs(probs_a - probs_b), colorscale='RdYlGn_r', showscale=True),
                        text=labels_a, hovertemplate="<b>%{text}</b><br>A: %{x:.3f}<br>B: %{y:.3f}"
                    ))
                    fig.add_trace(pgo.Scatter(x=[0, 1], y=[0, 1], mode='lines', line=dict(dash='dash', color='gray'), name='Perfect Agreement'))
                    fig.update_layout(
                        template=chart_template, title="Probability Correlation",
                        xaxis_title=f"{model_a} Probability", yaxis_title=f"{model_b} Probability",
                        font_size=14, width=700, height=600
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            elif comp_mode == "Statistical Comparison (requires test CSV)":
                st.markdown("""
                Upload a test CSV with columns: `drug_name` or `text` and `label_*` columns.
                Runs McNemar's test for paired model comparison.
                """)
                test_file = st.file_uploader("Upload test CSV", type=["csv"])
                
                if test_file:
                    df_test = pd.read_csv(test_file)
                    text_col = "drug_name" if "drug_name" in df_test.columns else "text"
                    if text_col not in df_test.columns:
                        st.error(f"CSV must have '{text_col}' column")
                    else:
                        # Get predictions
                        bundle_a = all_bundles[model_a]
                        bundle_b = all_bundles[model_b]
                        
                        texts = df_test[text_col].astype(str).tolist()
                        out_a, labels_a, thr_a = predict_texts(bundle_a, texts, top_k=5)
                        out_b, labels_b, thr_b = predict_texts(bundle_b, texts, top_k=5)
                        
                        probs_a = np.array([o["probs"] for o in out_a])
                        probs_b = np.array([o["probs"] for o in out_b])
                        
                        preds_a = (probs_a >= thr_a).astype(int)
                        preds_b = (probs_b >= thr_b).astype(int)
                        
                        # Ground truth
                        label_cols_test = [c for c in df_test.columns if c.startswith("label_")]
                        if not label_cols_test:
                            st.warning("No label_* columns found for evaluation")
                        else:
                            y_true = df_test[label_cols_test].values
                            
                            # Overall metrics
                            from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
                            
                            f1_a = f1_score(y_true, preds_a, average='micro', zero_division=0)
                            f1_b = f1_score(y_true, preds_b, average='micro', zero_division=0)
                            prec_a = precision_score(y_true, preds_a, average='micro', zero_division=0)
                            prec_b = precision_score(y_true, preds_b, average='micro', zero_division=0)
                            rec_a = recall_score(y_true, preds_a, average='micro', zero_division=0)
                            rec_b = recall_score(y_true, preds_b, average='micro', zero_division=0)
                            
                            col1, col2 = st.columns(2)
                            with col1:
                                st.markdown(f"**{model_a}**")
                                st.metric("F1-micro", f"{f1_a:.4f}")
                                st.metric("Precision", f"{prec_a:.4f}")
                                st.metric("Recall", f"{rec_a:.4f}")
                            with col2:
                                st.markdown(f"**{model_b}**")
                                st.metric("F1-micro", f"{f1_b:.4f}")
                                st.metric("Precision", f"{prec_b:.4f}")
                                st.metric("Recall", f"{rec_b:.4f}")
                            
                            # McNemar's test
                            st.markdown("---")
                            st.subheader("McNemar's Test (Statistical Significance)")
                            mcnemar_results = _mcnemar_test(y_true.ravel(), preds_a.ravel(), preds_b.ravel())
                            st.metric("Chi-squared Statistic", f"{mcnemar_results['statistic']:.4f}")
                            st.metric("p-value", f"{mcnemar_results['p_value']:.4f}")
                            if mcnemar_results['p_value'] < 0.05:
                                st.success("✓ Models are statistically different (p < 0.05)")
                            else:
                                st.info("No significant difference (p ≥ 0.05)")
                            
                            # Per-label breakdown
                            st.markdown("---")
                            st.subheader("Per-Label F1 Comparison")
                            label_f1s = []
                            for i, lbl in enumerate(labels_a):
                                f1_a_lbl = f1_score(y_true[:, i], preds_a[:, i], zero_division=0)
                                f1_b_lbl = f1_score(y_true[:, i], preds_b[:, i], zero_division=0)
                                label_f1s.append({
                                    "Label": lbl,
                                    f"{model_a} F1": f1_a_lbl,
                                    f"{model_b} F1": f1_b_lbl,
                                    "Delta": f1_a_lbl - f1_b_lbl
                                })
                            df_label_f1 = pd.DataFrame(label_f1s).sort_values("Delta", key=abs, ascending=False).head(20)
                            st.dataframe(df_label_f1, use_container_width=True)
            
            elif comp_mode == "Calibration & Uncertainty Analysis":
                st.markdown("""
                Analyze calibration and uncertainty metrics. Requires test CSV with labels.
                """)
                test_file = st.file_uploader("Upload test CSV", type=["csv"], key="calib_upload")
                
                if test_file:
                    df_test = pd.read_csv(test_file)
                    text_col = "drug_name" if "drug_name" in df_test.columns else "text"
                    if text_col not in df_test.columns:
                        st.error(f"CSV must have '{text_col}' column")
                    else:
                        bundle_a = all_bundles[model_a]
                        bundle_b = all_bundles[model_b]
                        
                        texts = df_test[text_col].astype(str).tolist()
                        out_a, labels_a, thr_a = predict_texts(bundle_a, texts, top_k=5)
                        out_b, labels_b, thr_b = predict_texts(bundle_b, texts, top_k=5)
                        
                        probs_a = np.array([o["probs"] for o in out_a])
                        probs_b = np.array([o["probs"] for o in out_b])
                        
                        label_cols_test = [c for c in df_test.columns if c.startswith("label_")]
                        if not label_cols_test:
                            st.warning("No label_* columns found")
                        else:
                            y_true = df_test[label_cols_test].values
                            
                            # Brier scores
                            brier_a = _brier_score(y_true.ravel(), probs_a.ravel())
                            brier_b = _brier_score(y_true.ravel(), probs_b.ravel())
                            
                            # ECE
                            calib_a = _bin_calibration(y_true.ravel(), probs_a.ravel())
                            calib_b = _bin_calibration(y_true.ravel(), probs_b.ravel())
                            
                            col1, col2 = st.columns(2)
                            with col1:
                                st.markdown(f"**{model_a}**")
                                st.metric("Brier Score", f"{brier_a:.4f}")
                                st.metric("ECE", f"{calib_a['ece']:.4f}")
                            with col2:
                                st.markdown(f"**{model_b}**")
                                st.metric("Brier Score", f"{brier_b:.4f}")
                                st.metric("ECE", f"{calib_b['ece']:.4f}")
                            
                            # Reliability diagrams
                            st.markdown("---")
                            st.subheader("Calibration Curves")
                            fig = pgo.Figure()
                            # Model A
                            valid_a = calib_a['count'] > 0
                            fig.add_trace(pgo.Scatter(
                                x=calib_a['conf'][valid_a], y=calib_a['acc'][valid_a],
                                mode='lines+markers', name=model_a, line=dict(width=3)
                            ))
                            # Model B
                            valid_b = calib_b['count'] > 0
                            fig.add_trace(pgo.Scatter(
                                x=calib_b['conf'][valid_b], y=calib_b['acc'][valid_b],
                                mode='lines+markers', name=model_b, line=dict(width=3)
                            ))
                            # Perfect calibration
                            fig.add_trace(pgo.Scatter(
                                x=[0, 1], y=[0, 1], mode='lines',
                                line=dict(dash='dash', color='gray'), name='Perfect Calibration'
                            ))
                            fig.update_layout(
                                template=chart_template, title="Reliability Diagram",
                                xaxis_title="Mean Predicted Probability", yaxis_title="Fraction of Positives",
                                font_size=14, width=700, height=600
                            )
                            st.plotly_chart(fig, use_container_width=True)
                            
                            # Uncertainty distributions
                            st.markdown("---")
                            st.subheader("Uncertainty Distributions")
                            entropy_a = _uncertainty_entropy(probs_a.ravel())
                            entropy_b = _uncertainty_entropy(probs_b.ravel())
                            
                            fig = pgo.Figure()
                            fig.add_trace(pgo.Histogram(x=entropy_a, name=model_a, opacity=0.7, nbinsx=30))
                            fig.add_trace(pgo.Histogram(x=entropy_b, name=model_b, opacity=0.7, nbinsx=30))
                            fig.update_layout(
                                template=chart_template, title="Prediction Entropy Distribution",
                                xaxis_title="Entropy (bits)", yaxis_title="Frequency",
                                barmode='overlay', font_size=14
                            )
                            st.plotly_chart(fig, use_container_width=True)
            
            elif comp_mode == "Label-wise Performance Breakdown":
                st.markdown("""
                Detailed per-label comparison with support counts and confidence intervals.
                Requires test CSV with labels.
                """)
                test_file = st.file_uploader("Upload test CSV", type=["csv"], key="label_upload")
                
                if test_file:
                    df_test = pd.read_csv(test_file)
                    text_col = "drug_name" if "drug_name" in df_test.columns else "text"
                    if text_col not in df_test.columns:
                        st.error(f"CSV must have '{text_col}' column")
                    else:
                        bundle_a = all_bundles[model_a]
                        bundle_b = all_bundles[model_b]
                        
                        texts = df_test[text_col].astype(str).tolist()
                        out_a, labels_a, thr_a = predict_texts(bundle_a, texts, top_k=5)
                        out_b, labels_b, thr_b = predict_texts(bundle_b, texts, top_k=5)
                        
                        probs_a = np.array([o["probs"] for o in out_a])
                        probs_b = np.array([o["probs"] for o in out_b])
                        
                        label_cols_test = [c for c in df_test.columns if c.startswith("label_")]
                        if not label_cols_test:
                            st.warning("No label_* columns found")
                        else:
                            y_true = df_test[label_cols_test].values
                            preds_a = (probs_a >= thr_a).astype(int)
                            preds_b = (probs_b >= thr_b).astype(int)
                            
                            from sklearn.metrics import f1_score, precision_score, recall_score
                            
                            label_stats = []
                            for i, lbl in enumerate(labels_a):
                                support = int(y_true[:, i].sum())
                                if support == 0:
                                    continue
                                
                                f1_a = f1_score(y_true[:, i], preds_a[:, i], zero_division=0)
                                f1_b = f1_score(y_true[:, i], preds_b[:, i], zero_division=0)
                                prec_a = precision_score(y_true[:, i], preds_a[:, i], zero_division=0)
                                prec_b = precision_score(y_true[:, i], preds_b[:, i], zero_division=0)
                                rec_a = recall_score(y_true[:, i], preds_a[:, i], zero_division=0)
                                rec_b = recall_score(y_true[:, i], preds_b[:, i], zero_division=0)
                                
                                label_stats.append({
                                    "Label": lbl,
                                    "Support": support,
                                    f"{model_a} F1": f1_a,
                                    f"{model_b} F1": f1_b,
                                    f"{model_a} Prec": prec_a,
                                    f"{model_b} Prec": prec_b,
                                    f"{model_a} Rec": rec_a,
                                    f"{model_b} Rec": rec_b,
                                    "F1 Delta": f1_a - f1_b
                                })
                            
                            df_label_stats = pd.DataFrame(label_stats).sort_values("Support", ascending=False)
                            st.dataframe(df_label_stats, use_container_width=True)
                            
                            # Visualization
                            st.markdown("---")
                            st.subheader("F1 Score Comparison (Top 20 by Support)")
                            top20 = df_label_stats.head(20)
                            fig = pgo.Figure()
                            fig.add_trace(pgo.Bar(
                                x=top20["Label"], y=top20[f"{model_a} F1"],
                                name=model_a, marker_color='#7C3AED'
                            ))
                            fig.add_trace(pgo.Bar(
                                x=top20["Label"], y=top20[f"{model_b} F1"],
                                name=model_b, marker_color='#0EA5E9'
                            ))
                            fig.update_layout(
                                template=chart_template, title="Per-Label F1 Comparison",
                                xaxis_title="Label", yaxis_title="F1 Score",
                                barmode='group', font_size=12,
                                xaxis_tickangle=-45
                            )
                            st.plotly_chart(fig, use_container_width=True)


 

 
