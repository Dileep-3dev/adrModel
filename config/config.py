"""
Configuration settings for ADR Prediction System
"""

# Model Configuration
MODEL_CONFIG = {
    "mlp": {
        "hidden_dims": [96, 48],
        "dropout": 0.25,
        "learning_rate": 1e-3,
        "epochs": 8,
        "batch_size": 16
    },
    "cnn": {
        "hidden_dims": [96, 48],
        "dropout": 0.3,
        "learning_rate": 1e-3,
        "epochs": 10,
        "batch_size": 8
    },
    "ensemble": {
        "cv_folds": 3,
        "use_tfidf": True,
        "use_scaling": True,
        "lgbm_params": {
            "num_leaves": 15,
            "learning_rate": 0.05,
            "verbose": -1,
            "num_threads": 2
        },
        "xgb_params": {
            "max_depth": 4,
            "learning_rate": 0.1,
            "n_estimators": 60,
            "n_jobs": 2
        },
        "catboost_params": {
            "depth": 4,
            "learning_rate": 0.1,
            "iterations": 80,
            "thread_count": 2,
            "verbose": False
        }
    }
}

# Data Configuration
DATA_CONFIG = {
    "train_test_split": 0.8,
    "random_state": 42,
    "n_bits": 128,  # For molecular fingerprints (reduced for low-memory)
    "max_features": 300  # For TF-IDF (reduced for low-memory)
}

# FAERS Configuration
FAERS_CONFIG = {
    "base_url": "https://api.fda.gov/drug/event.json",
    "max_results_per_request": 1000,
    "max_total_results": 10000,
    "rate_limit_delay": 1.0,
    "timeout": 30,
    "retries": 3,
    "serious_events_only": True
}

# File Paths
PATHS = {
    "data_dir": "data",
    "models_dir": "models",
    "logs_dir": "logs",
    "results_dir": "results"
}

# Web App Configuration
WEB_CONFIG = {
    "page_title": "ADR Prediction System",
    "page_icon": "💊",
    "layout": "wide",
    "max_upload_size": 200  # MB
}