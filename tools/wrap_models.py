"""
Tool to wrap standalone models into the full ensemble bundle structure.
This allows any trained model to be used in the ADR Predictor app.
"""
import argparse
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def create_compatible_bundle(
    model_path: str,
    vectorizer_word_path: str,
    vectorizer_char_path: str,
    label_cols_path: str,
    output_path: str,
    model_name: str = "custom_model",
    ensemble_weight: float = 1.0
):
    """
    Wrap a standalone model into a compatible bundle structure.
    
    Args:
        model_path: Path to the trained model (joblib/pkl)
        vectorizer_word_path: Path to word TF-IDF vectorizer
        vectorizer_char_path: Path to character TF-IDF vectorizer
        label_cols_path: Path to CSV with label columns or list
        output_path: Where to save the wrapped bundle
        model_name: Name for this model family
        ensemble_weight: Weight for this model in ensemble
    """
    print(f"Loading model from {model_path}...")
    model = joblib.load(model_path)
    
    print(f"Loading vectorizers...")
    v_word = joblib.load(vectorizer_word_path)
    v_char = joblib.load(vectorizer_char_path)
    
    print(f"Loading label columns...")
    if label_cols_path.endswith('.csv'):
        df = pd.read_csv(label_cols_path, nrows=1)
        label_cols = [c for c in df.columns if c.startswith('label_')]
    else:
        with open(label_cols_path, 'r') as f:
            label_cols = [line.strip() for line in f if line.strip()]
    
    print(f"Found {len(label_cols)} labels")
    
    # Wrap model: assume it's a list of per-label models or single multi-output
    if isinstance(model, list):
        # Already per-label list
        models_dict = {model_name: model}
    else:
        # Single model - wrap it as one model per label
        models_dict = {model_name: [[model]] * len(label_cols)}
    
    # Default thresholds
    thresholds = np.full(len(label_cols), 0.5)
    
    bundle = {
        "vectorizer_word": v_word,
        "vectorizer_char": v_char,
        "label_cols": label_cols,
        "models": models_dict,
        "ensemble_weights": {model_name: ensemble_weight},
        "ensemble_thresholds": thresholds.tolist(),
        "metadata": {
            "model_name": model_name,
            "source": model_path,
            "wrapped_by": "wrap_models.py"
        }
    }
    
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    joblib.dump(bundle, output_path)
    print(f"✓ Saved compatible bundle to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Wrap standalone models into compatible bundles")
    parser.add_argument("--model", required=True, help="Path to model file")
    parser.add_argument("--word-vec", required=True, help="Path to word vectorizer")
    parser.add_argument("--char-vec", required=True, help="Path to char vectorizer")
    parser.add_argument("--labels", required=True, help="Path to label columns (CSV or txt)")
    parser.add_argument("--output", required=True, help="Output bundle path")
    parser.add_argument("--name", default="custom_model", help="Model name")
    parser.add_argument("--weight", type=float, default=1.0, help="Ensemble weight")
    
    args = parser.parse_args()
    
    create_compatible_bundle(
        args.model,
        args.word_vec,
        args.char_vec,
        args.labels,
        args.output,
        args.name,
        args.weight
    )


if __name__ == "__main__":
    main()
