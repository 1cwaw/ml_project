"""Run Part B Stage 2: cancellation-risk modelling and cost-based thresholding."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.features import build_features
from src.modeling import make_model_pipeline


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
REPORT_PATH = REPORTS / "partB_cancel_risk.md"
PIPELINE_PATH = MODELS / "cancel_pipeline.joblib"
THRESHOLD_PATH = MODELS / "cancel_threshold.json"
SEED = 42
FALSE_NEGATIVE_COST = 120.0
FALSE_POSITIVE_COST = 15.0


def md_table(headers: list[str], rows: list[list[object]]) -> str:
    def cell(value: object) -> str:
        if value is None:
            return ""
        if isinstance(value, (float, np.floating)):
            if not np.isfinite(value):
                return "NA"
            return f"{float(value):.4f}"
        return str(value).replace("|", "\\|").replace("\n", "<br>")

    return "\n".join(
        [
            "| " + " | ".join(cell(value) for value in headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *["| " + " | ".join(cell(value) for value in row) + " |" for row in rows],
        ]
    )


def confusion_summary(y_true: np.ndarray, probability: np.ndarray, threshold: float) -> dict:
    predicted = (probability >= threshold).astype(int)
    matrix = confusion_matrix(y_true, predicted, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    precision = float(precision_score(y_true, predicted, zero_division=0))
    recall = float(recall_score(y_true, predicted, zero_division=0))
    f1 = float(f1_score(y_true, predicted, zero_division=0))
    manual_precision = tp / (tp + fp) if (tp + fp) else 0.0
    manual_recall = tp / (tp + fn) if (tp + fn) else 0.0
    manual_f1 = (
        2 * manual_precision * manual_recall / (manual_precision + manual_recall)
        if (manual_precision + manual_recall)
        else 0.0
    )
    assert abs(manual_precision - precision) < 1e-12
    assert abs(manual_recall - recall) < 1e-12
    assert abs(manual_f1 - f1) < 1e-12
    cost = (FALSE_NEGATIVE_COST * fn + FALSE_POSITIVE_COST * fp) / len(y_true) * 1000
    return {
        "matrix": matrix,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "cost_per_1000": float(cost),
        "accuracy": float(accuracy_score(y_true, predicted)),
    }


def matrix_rows(matrix: np.ndarray) -> list[list[object]]:
    return [["Actual 0", int(matrix[0, 0]), int(matrix[0, 1])], ["Actual 1", int(matrix[1, 0]), int(matrix[1, 1])]]


def business_cost(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> tuple[float, int, int]:
    predicted = (probabilities >= threshold).astype(int)
    false_negatives = int(np.sum((y_true == 1) & (predicted == 0)))
    false_positives = int(np.sum((y_true == 0) & (predicted == 1)))
    cost = (
        FALSE_NEGATIVE_COST * false_negatives + FALSE_POSITIVE_COST * false_positives
    ) / len(y_true) * 1000
    return float(cost), false_negatives, false_positives


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    np.random.seed(SEED)
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)

    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    y_train = train["cancelled"].astype(int).to_numpy()
    y_test = test["cancelled"].astype(int).to_numpy()
    x_train = train.drop(columns=["cancelled", "delivery_time_min", "refund_issued"])
    x_test = test.drop(columns=["cancelled", "delivery_time_min", "refund_issued"])
    freq_counts = train["restaurant_id"].value_counts().to_dict()
    negative_count = int(np.sum(y_train == 0))
    positive_count = int(np.sum(y_train == 1))
    scale_pos_weight = negative_count / positive_count
    balanced_class_weight = {
        0: len(y_train) / (2 * negative_count),
        1: len(y_train) / (2 * positive_count),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # The deliberate leakage example is a reporting-only audit model.
    leakage_features = ["refund_issued", "delivery_time_min"]
    leakage_model = LogisticRegression()
    leakage_model.fit(train[leakage_features], y_train)
    leakage_probability = leakage_model.predict_proba(test[leakage_features])[:, 1]
    leakage_roc_auc = float(roc_auc_score(y_test, leakage_probability))

    # Exact default and class-weighted logistic fits for threshold-0.5 diagnostics.
    logistic_default = make_model_pipeline(
        LogisticRegression(), freq_counts, drop_first=True
    )
    logistic_default.fit(x_train, y_train)
    logistic_default_probability = logistic_default.predict_proba(x_test)[:, 1]
    logistic_default_05 = confusion_summary(y_test, logistic_default_probability, 0.5)

    logistic_weighted = make_model_pipeline(
        LogisticRegression(class_weight=balanced_class_weight),
        freq_counts,
        drop_first=True,
    )
    logistic_weighted.fit(x_train, y_train)
    logistic_weighted_probability = logistic_weighted.predict_proba(x_test)[:, 1]
    logistic_weighted_05 = confusion_summary(y_test, logistic_weighted_probability, 0.5)

    five_probability_rows: list[list[object]] = []
    five_test = test.head(5)
    five_predictions = (logistic_default_probability[:5] >= 0.5).astype(int)
    for (_, row), probability, label in zip(
        five_test.iterrows(), logistic_default_probability[:5], five_predictions
    ):
        five_probability_rows.append(
            [int(row["order_id"]), int(row["cancelled"]), float(probability), int(label)]
        )

    # Same shuffled stratified folds are passed to all five approaches.
    scorers = {
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "pr_auc": "average_precision",
        "roc_auc": "roc_auc",
    }
    approaches = [
        (
            "Logistic regression (default)",
            lambda: make_model_pipeline(LogisticRegression(), freq_counts, drop_first=True),
        ),
        (
            "Logistic regression (class weights)",
            lambda: make_model_pipeline(
                LogisticRegression(class_weight=balanced_class_weight),
                freq_counts,
                drop_first=True,
            ),
        ),
        (
            "Logistic regression + SMOTE",
            lambda: make_model_pipeline(
                LogisticRegression(),
                freq_counts,
                drop_first=True,
                sampler=SMOTE(random_state=SEED),
            ),
        ),
        (
            "Random forest (class weights)",
            lambda: make_model_pipeline(
                RandomForestClassifier(
                    n_estimators=160,
                    max_depth=10,
                    min_samples_leaf=4,
                    class_weight="balanced",
                    random_state=SEED,
                    n_jobs=1,
                ),
                freq_counts,
                drop_first=False,
            ),
        ),
        (
            "XGBoost (scale_pos_weight)",
            lambda: make_model_pipeline(
                XGBClassifier(
                    n_estimators=250,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    reg_lambda=1.0,
                    scale_pos_weight=scale_pos_weight,
                    objective="binary:logistic",
                    eval_metric="aucpr",
                    tree_method="hist",
                    random_state=SEED,
                    n_jobs=4,
                ),
                freq_counts,
                drop_first=False,
            ),
        ),
    ]
    cv_results: list[dict[str, object]] = []
    approach_rows: list[list[object]] = []
    for approach_index, (approach_name, builder) in enumerate(approaches, start=1):
        print(f"Cross-validating approach {approach_index}/5: {approach_name}", flush=True)
        estimator = builder()
        scores = cross_validate(
            estimator,
            x_train,
            y_train,
            scoring=scorers,
            cv=cv,
            n_jobs=1,
            return_train_score=False,
            error_score="raise",
        )
        result = {
            "name": approach_name,
            "builder": builder,
            "pr_auc_mean": float(np.mean(scores["test_pr_auc"])),
            "pr_auc_std": float(np.std(scores["test_pr_auc"], ddof=1)),
            "precision_mean": float(np.mean(scores["test_precision"])),
            "recall_mean": float(np.mean(scores["test_recall"])),
            "f1_mean": float(np.mean(scores["test_f1"])),
            "roc_auc_mean": float(np.mean(scores["test_roc_auc"])),
        }
        cv_results.append(result)
        approach_rows.append(
            [
                approach_name,
                result["precision_mean"],
                result["recall_mean"],
                result["f1_mean"],
                result["pr_auc_mean"],
                result["pr_auc_std"],
                result["roc_auc_mean"],
            ]
        )
        print(
            f"  mean PR-AUC={result['pr_auc_mean']:.4f} (fold SD={result['pr_auc_std']:.4f})",
            flush=True,
        )

    cv_results.sort(key=lambda item: float(item["pr_auc_mean"]), reverse=True)
    approach_rows.sort(key=lambda row: float(row[4]), reverse=True)
    selected_approach = cv_results[0]
    next_approach = cv_results[1]
    near_tie = (
        float(selected_approach["pr_auc_mean"]) - float(next_approach["pr_auc_mean"])
        < float(selected_approach["pr_auc_std"])
    )

    print("Fitting the unpruned and fixed-pruning decision trees", flush=True)
    # The decision tree is a separate interpretability/pruning comparison; pruning is fixed a priori.
    unpruned_tree = make_model_pipeline(
        DecisionTreeClassifier(criterion="gini", random_state=SEED),
        freq_counts,
        drop_first=False,
    )
    unpruned_tree.fit(x_train, y_train)
    unpruned_train_pr = float(
        average_precision_score(y_train, unpruned_tree.predict_proba(x_train)[:, 1])
    )
    unpruned_test_pr = float(
        average_precision_score(y_test, unpruned_tree.predict_proba(x_test)[:, 1])
    )
    pruned_tree = make_model_pipeline(
        DecisionTreeClassifier(
            criterion="gini", max_depth=4, min_samples_leaf=40, random_state=SEED
        ),
        freq_counts,
        drop_first=False,
    )
    pruned_tree.fit(x_train, y_train)
    pruned_train_pr = float(
        average_precision_score(y_train, pruned_tree.predict_proba(x_train)[:, 1])
    )
    pruned_test_pr = float(
        average_precision_score(y_test, pruned_tree.predict_proba(x_test)[:, 1])
    )
    unpruned_gap = unpruned_train_pr - unpruned_test_pr
    pruned_gap = pruned_train_pr - pruned_test_pr
    root_counts = np.bincount(y_train, minlength=2).astype(float)
    root_proportions = root_counts / root_counts.sum()
    manual_root_gini = float(1.0 - np.square(root_proportions).sum())
    library_root_gini = float(unpruned_tree.named_steps["model"].tree_.impurity[0])
    assert abs(manual_root_gini - library_root_gini) <= 1e-9
    tree_feature_names = pruned_tree.named_steps["preprocess"].get_feature_names_out()
    pruned_tree_rules = export_text(
        pruned_tree.named_steps["model"],
        feature_names=list(tree_feature_names),
        max_depth=4,
    )

    print("Generating training-only out-of-fold probabilities for cost threshold selection", flush=True)
    # Training OOF probabilities choose an operating threshold by the specified business cost.
    chosen_oof_probability = cross_val_predict_proba(
        selected_approach["builder"](), x_train, y_train, cv
    )
    threshold_rows: list[list[object]] = []
    threshold_costs: list[tuple[float, float, int, int]] = []
    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    for threshold in thresholds:
        cost, false_negatives, false_positives = business_cost(
            y_train, chosen_oof_probability, float(threshold)
        )
        threshold_costs.append((cost, float(threshold), false_negatives, false_positives))
        threshold_rows.append(
            [float(threshold), cost, false_negatives, false_positives]
        )
    best_cost, best_threshold, best_oof_fn, best_oof_fp = min(
        threshold_costs, key=lambda item: (item[0], item[1])
    )

    # Fit the chosen approach on the full training split. Threshold is already fixed.
    final_pipeline = selected_approach["builder"]()
    final_pipeline.fit(x_train, y_train)
    chosen_test_probability = final_pipeline.predict_proba(x_test)[:, 1]
    test_pr_auc = float(average_precision_score(y_test, chosen_test_probability))
    chosen_test_05 = confusion_summary(y_test, chosen_test_probability, 0.5)
    chosen_test_cost_threshold = confusion_summary(
        y_test, chosen_test_probability, best_threshold
    )

    print("Fitting XGBoost for SHAP explanations", flush=True)
    # SHAP for XGBoost even when another candidate wins model selection.
    xgb_shap_model = XGBClassifier(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        random_state=SEED,
        n_jobs=4,
    )
    xgb_shap_pipeline = make_model_pipeline(
        xgb_shap_model, freq_counts, drop_first=False
    )
    xgb_shap_pipeline.fit(x_train, y_train)
    xgb_fitted = xgb_shap_pipeline.named_steps["model"]
    xgb_preprocessor = xgb_shap_pipeline.named_steps["preprocess"]
    xgb_test_features = build_features(x_test, freq_counts)
    xgb_test_matrix = xgb_preprocessor.transform(xgb_test_features)
    xgb_feature_names = xgb_preprocessor.get_feature_names_out()
    xgb_test_probability = xgb_fitted.predict_proba(xgb_test_matrix)[:, 1]
    explainer = shap.TreeExplainer(xgb_fitted, model_output="raw")
    shap_values_raw = explainer.shap_values(xgb_test_matrix)
    if isinstance(shap_values_raw, list):
        shap_values_raw = shap_values_raw[-1]
    shap_values = np.asarray(shap_values_raw, dtype=float)
    base_value_array = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
    base_value = float(base_value_array[-1])
    xgb_raw_margin = np.asarray(
        xgb_fitted.predict(xgb_test_matrix, output_margin=True), dtype=float
    ).reshape(-1)
    shap_reconstruction_error = np.abs(
        base_value + shap_values.sum(axis=1) - xgb_raw_margin
    )
    selected_shap_rows = [
        int(np.argmax(xgb_test_probability)),
        int(np.argsort(xgb_test_probability)[len(xgb_test_probability) // 2]),
        int(np.argmin(xgb_test_probability)),
    ]
    assert all(float(shap_reconstruction_error[index]) <= 1e-4 for index in selected_shap_rows)
    global_shap = np.mean(np.abs(shap_values), axis=0)
    global_top_indices = np.argsort(global_shap)[::-1][:5]
    global_shap_rows = [
        [str(xgb_feature_names[i]), float(global_shap[i])] for i in global_top_indices
    ]
    shap_order_names = ["highest predicted risk", "near-median predicted risk", "lowest predicted risk"]
    order_shap_rows: list[list[object]] = []
    order_plain_language: list[str] = []
    for label, row_index in zip(shap_order_names, selected_shap_rows):
        order_values = shap_values[row_index]
        top_indices = np.argsort(np.abs(order_values))[::-1][:3]
        order_id = int(test.iloc[row_index]["order_id"])
        probability = float(xgb_test_probability[row_index])
        top_summary: list[str] = []
        for feature_index in top_indices:
            feature = str(xgb_feature_names[feature_index])
            contribution = float(order_values[feature_index])
            order_shap_rows.append(
                [label, order_id, probability, base_value, feature, contribution]
            )
            top_summary.append(f"{feature} ({contribution:+.3f})")
        order_plain_language.append(
            f"Order {order_id} ({label}, XGBoost probability {probability:.3f}) is most influenced by {', '.join(top_summary)}; positive contributions raise log-odds and negative contributions lower them."
        )

    # Threshold artifact is the only operating threshold used by Part E.
    threshold_artifact = {
        "threshold": float(best_threshold),
        "selected_model": str(selected_approach["name"]),
        "selection_method": "minimum expected business cost on training out-of-fold probabilities; ties choose lower threshold",
        "false_negative_cost_inr": FALSE_NEGATIVE_COST,
        "false_positive_cost_inr": FALSE_POSITIVE_COST,
        "oof_cost_inr_per_1000": float(best_cost),
        "oof_false_negatives": int(best_oof_fn),
        "oof_false_positives": int(best_oof_fp),
        "training_positive_rate": float(np.mean(y_train)),
    }
    THRESHOLD_PATH.write_text(json.dumps(threshold_artifact, indent=2), encoding="utf-8")
    joblib.dump(final_pipeline, PIPELINE_PATH, compress=3)
    pipeline_size_mb = PIPELINE_PATH.stat().st_size / (1024 * 1024)

    train_positive_rate = float(np.mean(y_train))
    test_positive_rate = float(np.mean(y_test))
    no_skill_pr_auc = test_positive_rate
    never_cancel_accuracy = float(np.mean(y_test == 0))
    default_test_metrics = {
        "precision": float(precision_score(y_test, logistic_default_probability >= 0.5, zero_division=0)),
        "recall": float(recall_score(y_test, logistic_default_probability >= 0.5, zero_division=0)),
        "f1": float(f1_score(y_test, logistic_default_probability >= 0.5, zero_division=0)),
    }
    weighted_test_metrics = {
        "precision": float(precision_score(y_test, logistic_weighted_probability >= 0.5, zero_division=0)),
        "recall": float(recall_score(y_test, logistic_weighted_probability >= 0.5, zero_division=0)),
        "f1": float(f1_score(y_test, logistic_weighted_probability >= 0.5, zero_division=0)),
    }

    # Report tables.
    class_rows = [
        ["train", int(np.sum(y_train == 0)), int(np.sum(y_train == 1)), train_positive_rate],
        ["test", int(np.sum(y_test == 0)), int(np.sum(y_test == 1)), test_positive_rate],
    ]
    logistic_metric_rows = [
        ["Default logistic regression", *default_test_metrics.values(), logistic_default_05["accuracy"]],
        ["Class-weighted logistic regression", *weighted_test_metrics.values(), logistic_weighted_05["accuracy"]],
    ]
    test_cost_rows = []
    for label, summary in [
        ("0.50 default threshold", chosen_test_05),
        (f"Cost-selected threshold {best_threshold:.2f}", chosen_test_cost_threshold),
    ]:
        test_cost_rows.append(
            [
                label,
                summary["tn"], summary["fp"], summary["fn"], summary["tp"],
                summary["precision"], summary["recall"], summary["f1"],
                summary["cost_per_1000"],
            ]
        )
    tree_rows = [
        ["Unpruned", unpruned_train_pr, unpruned_test_pr, unpruned_gap],
        ["Pruned (max_depth=4, min_samples_leaf=40)", pruned_train_pr, pruned_test_pr, pruned_gap],
    ]

    report = [
        "# Part B — Stage 2: Cancellation-Risk Classification",
        "",
        "## Problem framing and imbalance",
        "",
        "The positive class is `cancelled=1`. A false negative (a cancellation not flagged) costs INR 120 in wasted rider dispatch; a false positive (a completed order flagged) costs INR 15 in a proactive confirmation call. All five compared approaches use the same shuffled, stratified five-fold split of `data/train.csv` (seed 42).",
        "",
        md_table(["Split", "Not cancelled (0)", "Cancelled (1)", "Positive rate"], class_rows),
        "",
        f"A never-cancelled classifier has test accuracy **{never_cancel_accuracy:.4f}**. The no-skill precision–recall AUC is the test positive rate, **{no_skill_pr_auc:.4f}**. Accuracy is misleading because predicting the majority class can look strong while missing nearly every cancellation; ROC-AUC can also obscure performance on a rare positive class. Average precision (reported here as PR-AUC) focuses on precision/recall for the positive class and is the selection metric.",
        "",
        "## Leakage audit",
        "",
        f"A reporting-only logistic regression using `refund_issued` and `delivery_time_min` achieved test ROC-AUC **{leakage_roc_auc:.4f}**. This inflated score is not eligible for deployment: `delivery_time_min` is a future completed-order outcome, and `refund_issued` is recorded after resolution (and is directly tied to cancellations in this synthetic generator). Both are excluded from every leak-free model below. The ETA feature timing decisions are unchanged: actual `prep_time_min` is excluded; `rider_load` is retained under the after-rider-assignment scoring assumption.",
        "",
        "## Logistic regression diagnostics at threshold 0.50",
        "",
        "Class weights are inverse-frequency weights computed from the training labels: "
        f"class 0 = {balanced_class_weight[0]:.4f}, class 1 = {balanced_class_weight[1]:.4f}.",
        "",
        md_table(["Model", "Precision", "Recall", "F1", "Accuracy"], logistic_metric_rows),
        "",
        "Default logistic-regression confusion matrix (rows are actual, columns are predicted):",
        "",
        md_table(["Actual", "Predicted 0", "Predicted 1"], matrix_rows(logistic_default_05["matrix"])),
        "",
        "Class-weighted logistic-regression confusion matrix (rows are actual, columns are predicted):",
        "",
        md_table(["Actual", "Predicted 0", "Predicted 1"], matrix_rows(logistic_weighted_05["matrix"])),
        "",
        "The default model's precision, recall, and F1 were recomputed from TN/FP/FN/TP and asserted equal to the library metrics within 1e-12. Hard class predictions are not probabilities; the probability column below retains risk information that a 0/1 thresholded label hides.",
        "",
        md_table(["Order ID", "Actual cancelled", "Predicted probability", "Predicted class at 0.50"], five_probability_rows),
        "",
        "## Five-approach cross-validation comparison",
        "",
        "Scores are means across the same five stratified folds; the PR-AUC column is average precision. Precision, recall, and F1 use the estimator's default 0.50 class threshold. SMOTE is an `imblearn.pipeline.Pipeline` step after preprocessing, so oversampling occurs only inside each training fold and never on its validation fold or the test set.",
        "",
        md_table(["Approach", "Mean precision", "Mean recall", "Mean F1", "Mean PR-AUC", "PR-AUC fold SD", "Mean ROC-AUC"], approach_rows),
        "",
        f"Selected by the highest mean cross-validated PR-AUC: **{selected_approach['name']}**. The second-best mean was {float(next_approach['pr_auc_mean']):.4f}; the difference from the best was {float(selected_approach['pr_auc_mean']) - float(next_approach['pr_auc_mean']):.4f}, versus a top-model fold SD of {float(selected_approach['pr_auc_std']):.4f}. {'The top two are within one fold SD, so this is a near-tie; the stated mean-PR-AUC rule still selects the first.' if near_tie else 'The top two differ by at least one fold SD.'}",
        "",
        "## Decision tree interpretability and pruning",
        "",
        md_table(["Tree", "Train PR-AUC", "Test PR-AUC", "Train–test gap"], tree_rows),
        "",
        f"The unpruned tree's root Gini impurity was recomputed as 1 − Σpᵢ² = {manual_root_gini:.8f}; the library value was {library_root_gini:.8f}; absolute difference {abs(manual_root_gini-library_root_gini):.2e} (assertion passed). Pruning used fixed max_depth=4 and min_samples_leaf=40 rather than test-set tuning. The train–test PR-AUC gap changed from {unpruned_gap:.4f} to {pruned_gap:.4f}.",
        "",
        "Pruned tree rules (maximum depth 4):",
        "",
        "```text",
        pruned_tree_rules.rstrip(),
        "```",
        "",
        "## Threshold selection by business cost",
        "",
        f"The selected approach's training out-of-fold probabilities were swept from 0.05 to 0.95 in 0.01 steps. Cost = (INR 120 × false negatives + INR 15 × false positives) / order count × 1,000. The minimum-cost threshold is **{best_threshold:.2f}**, with OOF cost INR **{best_cost:.2f} per 1,000 orders** (FN={best_oof_fn}, FP={best_oof_fp}); ties choose the lower threshold.",
        "",
        md_table(["Threshold", "OOF cost (INR/1,000)", "False negatives", "False positives"], threshold_rows),
        "",
        "On the untouched test split, the selected model's PR-AUC is "
        f"**{test_pr_auc:.4f}**. Test results at the standard 0.50 threshold and the fixed OOF cost threshold are:",
        "",
        md_table(["Threshold", "TN", "FP", "FN", "TP", "Precision", "Recall", "F1", "Cost (INR/1,000)"], test_cost_rows),
        "",
        "Cost-selected threshold confusion matrix (rows are actual, columns are predicted):",
        "",
        md_table(["Actual", "Predicted 0", "Predicted 1"], matrix_rows(chosen_test_cost_threshold["matrix"])),
        "",
        "The fixed threshold and the fitted classifier are saved for serving; the threshold was never selected from test outcomes.",
        "",
        "## XGBoost explanation with SHAP",
        "",
        "XGBoost is included in the comparison. SHAP is computed with a tree explainer even if another approach wins. Values are on the raw log-odds margin; base value plus all feature contributions reconstructs the model margin for the three shown test orders.",
        "",
        md_table(["Feature", "Mean absolute SHAP value"], global_shap_rows),
        "",
        md_table(["Risk position", "Order ID", "XGB risk probability", "Base value", "Top feature", "SHAP contribution"], order_shap_rows),
        "",
        f"For the selected highest-, near-median-, and lowest-risk explanations, maximum absolute additivity error was {max(float(shap_reconstruction_error[index]) for index in selected_shap_rows):.2e}; each is within 1e-4 of the XGBoost raw margin.",
        "",
        *order_plain_language,
        "",
        "## Saved artefacts",
        "",
        f"The selected leak-free pipeline ({selected_approach['name']}) is saved at `models/cancel_pipeline.joblib` ({pipeline_size_mb:.2f} MB; limit 25 MB). The cost-selected threshold is in `models/cancel_threshold.json`: `{best_threshold:.2f}`. The saved pipeline begins with the shared `build_features` transformer and contains the fitted preprocessing steps; model files must never be loaded from an untrusted source.",
        "",
    ]
    REPORT_PATH.write_text("\n".join(report), encoding="utf-8")

    print("CV approach means (precision, recall, F1, PR-AUC, ROC-AUC):")
    for row in approach_rows:
        print(f"{row[0]}: {row[1]:.4f}, {row[2]:.4f}, {row[3]:.4f}, {row[4]:.4f}, {row[6]:.4f}")
    print(f"selected approach: {selected_approach['name']}")
    print(f"test PR-AUC: {test_pr_auc:.4f}; cost threshold: {best_threshold:.2f}; OOF cost/1000: INR {best_cost:.2f}")
    print(f"test cost/1000 at threshold / 0.50: INR {chosen_test_cost_threshold['cost_per_1000']:.2f} / INR {chosen_test_05['cost_per_1000']:.2f}")
    print(f"SHAP max additivity error on selected orders: {max(float(shap_reconstruction_error[index]) for index in selected_shap_rows):.3e}")
    print(f"saved pipeline size: {pipeline_size_mb:.3f} MB; report: {REPORT_PATH.relative_to(ROOT)}")


def cross_val_predict_proba(estimator, x: pd.DataFrame, y: np.ndarray, cv) -> np.ndarray:
    """Return out-of-fold positive probabilities using exactly the supplied folds."""
    from sklearn.model_selection import cross_val_predict

    return cross_val_predict(
        estimator,
        x,
        y,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]


if __name__ == "__main__":
    main()
