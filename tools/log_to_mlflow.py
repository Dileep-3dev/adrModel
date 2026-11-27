import argparse
import json
import os
from typing import Any, Dict

import mlflow


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=os.path.join("models", "ovr_ensemble_bundle.joblib"))
    ap.add_argument("--metrics", default=os.path.join("results", "ovr_ensemble_metrics.json"))
    ap.add_argument("--calibration", default=os.path.join("results", "calibration.json"))
    ap.add_argument("--experiment", default="ADR")
    ap.add_argument("--run-name", default="posthoc-log")
    args = ap.parse_args()

    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name=args.run_name):
        # Params
        mlflow.log_param("bundle_path", args.bundle)
        mlflow.log_param("metrics_path", args.metrics)
        mlflow.log_param("calibration_path", args.calibration)

        # Metrics
        if os.path.exists(args.metrics):
            with open(args.metrics, "r", encoding="utf-8") as f:
                m: Dict[str, Any] = json.load(f)
            # Flatten metrics dict if nested
            def _flatten(prefix: str, d: Dict[str, Any]):
                out = {}
                for k, v in d.items():
                    key = f"{prefix}{k}" if prefix else k
                    if isinstance(v, dict):
                        out.update(_flatten(key + ".", v))
                    else:
                        try:
                            out[key] = float(v)
                        except Exception:
                            pass
                return out
            flat = _flatten("", m)
            for k, v in flat.items():
                mlflow.log_metric(k, v)
            # Save original file as artifact
            mlflow.log_artifact(args.metrics, artifact_path="metrics")

        # Calibration
        if os.path.exists(args.calibration):
            mlflow.log_artifact(args.calibration, artifact_path="calibration")

        # Model artifact
        if os.path.exists(args.bundle):
            mlflow.log_artifact(args.bundle, artifact_path="model")

        print("Logged to MLflow experiment:", args.experiment)


if __name__ == "__main__":
    main()
