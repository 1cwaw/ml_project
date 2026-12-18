"""Evaluate data quality, model quality, and prediction outputs."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_FEATURE_COUNT = 30


def result(reasons: list[str], **metrics) -> dict:
    return {"pass": not reasons, "reasons": reasons, "metrics": metrics}


def data_quality_gate(train: pd.DataFrame, pipeline, min_minority: float = 0.05) -> dict:
    features = pipeline.steps[0][1].transform(train)
    processed = np.asarray(pipeline.steps[1][1].transform(features), dtype=float)
    target = train["cancelled"]
    reasons = []
    if not np.isfinite(processed).all():
        reasons.append("Imputed features contain missing or nonfinite values")
    if processed.shape[1] != EXPECTED_FEATURE_COUNT:
        reasons.append(f"Expected {EXPECTED_FEATURE_COUNT} features, found {processed.shape[1]}")
    if set(target.dropna().unique()) != {0, 1} or target.isna().any():
        reasons.append("Cancelled target must contain both binary values")
    constant = np.flatnonzero(np.ptp(processed, axis=0) == 0).tolist()
    if constant:
        reasons.append(f"Constant processed feature positions: {constant}")
    minority = float(target.value_counts(normalize=True).min())
    if minority < min_minority:
        reasons.append(f"Minority share below {min_minority:.3f}")
    return result(reasons, feature_count=processed.shape[1], minority_share=minority)


def model_gate(test: pd.DataFrame, train: pd.DataFrame, eta, cancel) -> tuple[dict, np.ndarray, np.ndarray]:
    eta_pred = np.asarray(eta.predict(test), dtype=float)
    probabilities = np.asarray(cancel.predict_proba(test)[:, 1], dtype=float)
    baseline = float(np.sqrt(mean_squared_error(test["delivery_time_min"], np.full(len(test), train["delivery_time_min"].mean()))))
    rmse = float(np.sqrt(mean_squared_error(test["delivery_time_min"], eta_pred)))
    positive_rate = float(test["cancelled"].mean())
    reasons = []
    if not np.isfinite(probabilities).all():
        reasons.append("Cancellation probabilities contain nonfinite values")
        pr_auc = 0.0
    else:
        pr_auc = float(average_precision_score(test["cancelled"], probabilities))
    if rmse > 0.7 * baseline:
        reasons.append("ETA RMSE improvement is below 30 percent")
    if pr_auc < 2 * positive_rate:
        reasons.append("Cancellation PR-AUC is below twice the positive rate")
    return result(reasons, eta_rmse=rmse, baseline_rmse=baseline, pr_auc=pr_auc,
                  positive_rate=positive_rate), eta_pred, probabilities


def output_gate(eta_predictions: np.ndarray, labels: np.ndarray) -> dict:
    reasons = []
    if not np.isfinite(eta_predictions).all() or not (eta_predictions > 0).all():
        reasons.append("ETA predictions must be finite and positive")
    if not np.isin(labels, [0, 1]).all():
        reasons.append("Cancellation labels must be 0 or 1")
    return result(reasons, eta_count=len(eta_predictions), label_count=len(labels))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--constant-feature", action="store_true")
    parser.add_argument("--min-minority", type=float, default=0.05)
    args = parser.parse_args()
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    eta = joblib.load(ROOT / "models" / "eta_pipeline.joblib")
    cancel = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    if args.constant_feature:
        train = train.copy()
        train["items"] = 1
    quality = data_quality_gate(train, cancel, args.min_minority)
    model, eta_predictions, probabilities = model_gate(test, pd.read_csv(ROOT / "data" / "train.csv"), eta, cancel)
    threshold = json.loads((ROOT / "models" / "cancel_threshold.json").read_text())["threshold"]
    output = output_gate(eta_predictions, (probabilities >= threshold).astype(int))
    gates = {"data_quality": quality, "model": model, "output": output}
    print(json.dumps(gates, indent=2))
    return 0 if all(gate["pass"] for gate in gates.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
