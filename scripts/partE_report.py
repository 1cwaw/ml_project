"""Generate Part E drift, fairness, privacy, and model documentation."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, mean_absolute_error, mean_squared_error

from mlops.drift import compare, shifted_test

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DOCS = ROOT / "docs"
REPORTS = ROOT / "reports"


def table(headers, rows):
    def cell(value):
        if isinstance(value, (float, np.floating)):
            return f"{value:.4f}"
        return str(value).replace("|", "\\|").replace("\n", " ")
    return "\n".join([
        "| " + " | ".join(map(cell, headers)) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *["| " + " | ".join(map(cell, row)) + " |" for row in rows],
    ])


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def ratio(a, b):
    return float(a / b) if b else 0.0


def fairness_rows(test, probabilities, threshold):
    frame = test[["city", "cancelled"]].copy()
    frame["flag"] = probabilities >= threshold
    rows = []
    for city, group in frame.groupby("city"):
        actual = group["cancelled"].to_numpy() == 1
        flag = group["flag"].to_numpy()
        tp = int((actual & flag).sum())
        fp = int((~actual & flag).sum())
        rows.append([city, len(group), int(actual.sum()), float(flag.mean()),
                     ratio(tp, actual.sum()), ratio(fp, (~actual).sum()), ratio(tp, flag.sum())])
    return rows


def privacy_rows():
    direct = {"order_id", "customer_id", "user_id", "ticket_id"}
    non_identifying = {
        "items", "order_value_inr", "distance_km", "prep_time_min", "rider_load",
        "weather", "payment_mode", "promo_used", "delivery_time_min", "cancelled",
        "refund_issued", "cuisine", "rating", "avg_prep_min", "price_tier",
        "monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share",
        "category", "doc_id", "expected_doc_id", "scope",
    }
    rows = []
    for filename in ("orders.csv", "restaurants.csv", "customers.csv", "interactions.csv",
                     "tickets.csv", "anomaly_truth.csv", "help_center.json", "golden_set.json",
                     "oos_questions.json"):
        path = DATA / filename
        if path.suffix == ".csv":
            keys = pd.read_csv(path, nrows=0).columns.tolist()
        else:
            records = json.loads(path.read_text(encoding="utf-8"))
            keys = sorted({key for record in records for key in record})
        for key in keys:
            if key in direct:
                kind = "direct identifier"
                reason = "Unique record or person key"
            elif key in non_identifying:
                kind = "non-identifying"
                reason = "General attribute or policy label on its own"
            else:
                kind = "quasi-identifier"
                reason = "Can identify or narrow a person or place when combined"
            if filename in ("help_center.json", "golden_set.json", "oos_questions.json") and key in ("text", "question"):
                kind, reason = "non-identifying", "Synthetic policy or evaluation text"
            rows.append([filename, key, kind, reason])
    return rows


def drift_rows(results):
    rows = []
    for name, values in results.items():
        rows.append([name, "no" if name == "prep_time_min" else "yes",
                     values["bins"], values["psi"], values.get("ks", "NA"),
                     f"{values['p_value']:.3g}" if "p_value" in values else "NA", values["flag"]])
    return rows


def main():
    DOCS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    eta = joblib.load(ROOT / "models" / "eta_pipeline.joblib")
    cancel = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    threshold = json.loads((ROOT / "models" / "cancel_threshold.json").read_text())["threshold"]
    eta_pred = eta.predict(test)
    probabilities = cancel.predict_proba(test)[:, 1]
    shifted = shifted_test(test)
    assert int((shifted["weather"] == "heavy_rain").sum()) == round(0.25 * len(test))
    normal_drift = compare(train, test)
    shifted_drift = compare(train, shifted)
    fair = fairness_rows(test, probabilities, threshold)
    selection = [row[3] for row in fair]
    tpr = [row[4] for row in fair]
    dp = max(selection) - min(selection)
    eo = max(tpr) - min(tpr)
    selection_ratio = ratio(min(selection), max(selection))
    fairness_table = table(["City", "Orders", "Cancellations", "Selection rate", "TPR", "FPR", "Precision"], fair)

    eta_segments = []
    for city, group in test.assign(pred=eta_pred).groupby("city"):
        eta_segments.append([city, len(group), rmse(group["delivery_time_min"], group["pred"]),
                             float(mean_absolute_error(group["delivery_time_min"], group["pred"]))])
    distance_segments = []
    segmented = test.assign(pred=eta_pred, band=pd.cut(test["distance_km"],
        [-np.inf, 3, 7, np.inf], labels=["short", "medium", "long"]).astype(object).fillna("missing"))
    for band, group in segmented.groupby("band"):
        distance_segments.append([band, len(group), rmse(group["delivery_time_min"], group["pred"])])
    eta_rmse = rmse(test["delivery_time_min"], eta_pred)
    eta_mae = float(mean_absolute_error(test["delivery_time_min"], eta_pred))
    pr_auc = float(average_precision_score(test["cancelled"], probabilities))
    flags = probabilities >= threshold
    precision = precision_score(test["cancelled"], flags, zero_division=0)
    recall = recall_score(test["cancelled"], flags, zero_division=0)
    f1 = f1_score(test["cancelled"], flags, zero_division=0)
    eta_card = [
        "# ETA model card", "",
        "## Intended use", "",
        "Estimate delivery time for synthetic orders after rider assignment. Use the estimate to inform planning and customer communication.",
        "", "## Training data", "",
        f"The Lasso pipeline was fitted on {len(train):,} cleaned synthetic training orders. The held-out test set contains {len(test):,} orders. Training frequency counts are stored in the feature builder.",
        "", "## Metrics", "",
        f"Test RMSE is {eta_rmse:.4f} minutes and MAE is {eta_mae:.4f} minutes.",
        "", table(["City", "Orders", "RMSE", "MAE"], eta_segments),
        "", table(["Distance band", "Orders", "RMSE"], distance_segments),
        "", "## Limitations and ethical considerations", "",
        "The data is synthetic. Missing distance and long trips have larger errors in the Part B analysis. Monitor errors by city and distance before using estimates in practice. The estimate should not be treated as a guarantee.",
        "",
    ]
    cancel_card = [
        "# Cancellation risk model card", "",
        "## Intended use", "",
        "Prioritize supportive order confirmation using the saved probability threshold. A person should review consequential decisions.",
        "", "## Training data", "",
        f"Default logistic regression was fitted on {len(train):,} cleaned synthetic training orders. The threshold of {threshold:.2f} was chosen using training out-of-fold business costs. The held-out test set contains {len(test):,} orders.",
        "", "## Metrics", "",
        f"Test average precision is {pr_auc:.4f}, precision is {precision:.4f}, recall is {recall:.4f}, and F1 is {f1:.4f}. The following city metrics use the saved threshold.",
        "", fairness_table,
        "", "## Limitations and ethical considerations", "",
        "The positive class is rare and city estimates have limited support. Probabilities may change with the order mix. Avoid punitive action based on a score and review differences in customer contact rates.",
        "",
    ]
    (DOCS / "model_card_eta.md").write_text("\n".join(eta_card), encoding="utf-8")
    (DOCS / "model_card_cancel_risk.md").write_text("\n".join(cancel_card), encoding="utf-8")

    bands = []
    for name, mask, action in [
        ("Below 0.10", probabilities < threshold, "No action"),
        ("0.10 to below 0.50", (probabilities >= threshold) & (probabilities < 0.5), "Proactive confirmation message"),
        ("0.50 and above", probabilities >= 0.5, "Human support call"),
    ]:
        actual = test.loc[mask, "cancelled"].to_numpy()
        cost = 120 * int((actual == 1).sum()) if action == "No action" else 15 * int((actual == 0).sum())
        bands.append([name, action, int(mask.sum()), 1000 * mask.mean(), cost / len(test) * 1000])

    report = [
        "# Part E — Serving and responsible AI", "",
        "## Drift", "",
        "The reference is the training split. Numeric comparisons ignore missing values and use reference quantile bins with duplicate edges removed. Weather includes missing as its own category. PSI thresholds are below 0.1 for no drift, 0.1 through 0.2 for monitoring, and above 0.2 for significant drift.",
        "", "### Original test split", "",
        table(["Input", "Model feature", "Bins", "PSI", "KS", "KS p", "Flag"], drift_rows(normal_drift)),
        "", "### Shifted test split", "",
        table(["Input", "Model feature", "Bins", "PSI", "KS", "KS p", "Flag"], drift_rows(shifted_drift)),
        "", f"The shifted copy adds 4 km to observed distances and has {int((shifted['weather'] == 'heavy_rain').sum())} heavy-rain rows, with seed 42.",
        "", "Investigate significant drift and check recent labelled performance before retraining. Retrain on reviewed recent data if the shift persists and the model fails the release gates.",
        "", "## Fairness", "", fairness_table,
        "", f"Demographic parity difference is {dp:.4f}, equal opportunity difference is {eo:.4f}, and the selection ratio is {selection_ratio:.4f}. The ratio {'is flagged below 0.80' if selection_ratio < 0.8 else 'is at least 0.80'}.",
        "", "City estimates have few cancellations and can vary substantially. Pilot a confirmation rule that excludes city and compare selection rates, recall and cost by city. Other features may still reflect city differences, and removing city may reduce predictive performance.",
        "", "## Privacy", "",
        "Direct identifiers are keys that identify an individual or record. Quasi-identifiers can narrow identity when combined. Non-identifying fields are classified in isolation, and linked records still require care.",
        "", table(["File", "Column or key", "Classification", "Reason"], privacy_rows()),
        "", "Pseudonymisation replaces identifiers with a token that can be linked back using separate information. Anonymisation removes the ability to reasonably identify a person from the data. Prediction logs omit identifiers entirely because the metrics do not require them.",
        "", "## Human oversight", "",
        table(["Risk band", "Action", "Test orders", "Orders per 1,000", "Cost proxy INR per 1,000"], bands),
        "", "The lower boundary is the training cost-selected threshold and 0.50 is the standard threshold included in the Part B sweep. Volumes use held-out predictions. The proxy charges INR 120 for a missed cancellation and INR 15 for a flagged completed order. Message and call costs were not separately measured, so estimate them before operational use.",
        "", "## Model documentation", "",
        "The model cards and decision records are in docs. The service loads the saved pipelines once and uses their stored feature construction and preprocessing.",
        "", "## Reproduction", "",
        "Run PYTHONPATH=. python scripts/partE_report.py from the repository root.",
        "",
    ]
    (REPORTS / "partE_serving_and_responsible_ai.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Fairness selection ratio {selection_ratio:.4f}. Distance PSI {normal_drift['distance_km']['psi']:.4f} to {shifted_drift['distance_km']['psi']:.4f}")
    print("Wrote Part E report and both model cards")


if __name__ == "__main__":
    main()
