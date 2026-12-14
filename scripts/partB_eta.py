"""Train, compare, select, and save the Part B Stage 1 ETA regressor."""

from __future__ import annotations

import hashlib
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_features


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
EXPERIMENTS = ROOT / "experiments"
REPORT_PATH = REPORTS / "partB_eta_model.md"
LOG_PATH = EXPERIMENTS / "experiment_log.csv"
MODEL_PATH = MODELS / "eta_pipeline.joblib"
SEED = 42
CV_SCORING = "neg_root_mean_squared_error"


def md_table(headers: list[str], rows: list[list[object]]) -> str:
    def cell(value: object) -> str:
        if value is None:
            return ""
        if isinstance(value, (float, np.floating)):
            if not np.isfinite(value):
                return "NA"
            return f"{float(value):.4f}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    return "\n".join(
        [
            "| " + " | ".join(cell(value) for value in headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *["| " + " | ".join(cell(value) for value in row) + " |" for row in rows],
        ]
    )


def rmse(actual: np.ndarray | pd.Series, predicted: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(actual, predicted)))


def make_preprocessor(drop_first: bool) -> ColumnTransformer:
    numeric = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    drop="first" if drop_first else None,
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=True,
    )


def make_pipeline(model, freq_counts: dict[int, int], drop_first: bool) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "build_features",
                FunctionTransformer(
                    build_features,
                    kw_args={"freq_counts": freq_counts},
                    validate=False,
                ),
            ),
            ("preprocess", make_preprocessor(drop_first=drop_first)),
            ("model", model),
        ]
    )


def params_json(params: dict) -> str:
    return json.dumps(
        params,
        sort_keys=True,
        default=lambda value: value.item() if hasattr(value, "item") else str(value),
    )


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
    np.random.seed(SEED)
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    EXPERIMENTS.mkdir(exist_ok=True)

    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    target = "delivery_time_min"
    y_train = train[target].astype(float)
    y_test = test[target].astype(float)
    x_train = train.drop(columns=[target])
    x_test = test.drop(columns=[target])

    # One fixed ETA validation split, reused for every validation and early-stop result.
    x_fit, x_val, y_fit, y_val = train_test_split(
        x_train, y_train, test_size=0.20, random_state=SEED
    )
    freq_counts = train["restaurant_id"].value_counts().to_dict()
    cv5 = KFold(n_splits=5, shuffle=True, random_state=SEED)
    experiment_records: list[dict[str, object]] = []
    train_hash = hashlib.sha256((DATA / "train.csv").read_bytes()).hexdigest()

    def add_record(
        run_id: str,
        model_name: str,
        params: dict,
        cv_mean: float | None,
        cv_std: float | None,
        validation_rmse: float | None,
        notes: str,
        *,
        test_rmse: float | None = None,
        test_mae: float | None = None,
        test_r2: float | None = None,
    ) -> None:
        experiment_records.append(
            {
                "run_id": run_id,
                "model": model_name,
                "data_version": train_hash,
                "params_json": params_json(params),
                "cv_rmse_mean": cv_mean,
                "cv_rmse_std": cv_std,
                "val_rmse": validation_rmse,
                "test_rmse": test_rmse,
                "test_mae": test_mae,
                "test_r2": test_r2,
                "notes": notes,
            }
        )

    def fit_validation(model, drop_first: bool) -> tuple[Pipeline, float]:
        pipeline = make_pipeline(model, freq_counts, drop_first=drop_first)
        pipeline.fit(x_fit, y_fit)
        prediction = pipeline.predict(x_val)
        return pipeline, rmse(y_val, prediction)

    def evaluate_grid_rows(
        search: GridSearchCV,
        family: str,
        params_key: str,
        model_factory,
        drop_first: bool,
    ) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        results = search.cv_results_
        for index, value in enumerate(results["param_model__" + params_key]):
            model_params = {params_key: value.item() if hasattr(value, "item") else value}
            _, validation_rmse = fit_validation(model_factory(**model_params), drop_first)
            cv_mean = float(-results["mean_test_score"][index])
            cv_std = float(results["std_test_score"][index])
            run_id = f"{family}_{params_key}_{value}"
            add_record(
                run_id,
                family,
                model_params,
                cv_mean,
                cv_std,
                validation_rmse,
                "Cross-validation on the ETA fit subset; validation score on the fixed ETA holdout.",
            )
            rows.append(
                {
                    "param": value.item() if hasattr(value, "item") else value,
                    "cv_mean": cv_mean,
                    "cv_std": cv_std,
                    "val_rmse": validation_rmse,
                }
            )
        return rows

    # Rank check and ordinary least-squares fit.
    linear_pipe, linear_val_rmse = fit_validation(
        LinearRegression(), drop_first=True
    )
    linear_preprocessor = linear_pipe.named_steps["preprocess"]
    linear_matrix = linear_preprocessor.transform(
        build_features(x_fit, freq_counts)
    )
    linear_matrix = np.asarray(linear_matrix)
    rank = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(linear_matrix)), linear_matrix])))
    expected_rank = int(linear_matrix.shape[1] + 1)
    assert rank == expected_rank, (
        f"Linear design is rank deficient: rank={rank}, expected={expected_rank}"
    )
    linear_names = linear_preprocessor.get_feature_names_out()
    linear_coefficients = linear_pipe.named_steps["model"].coef_
    linear_order = np.argsort(np.abs(linear_coefficients))[::-1]
    top_linear_rows: list[list[object]] = []
    category_encoder = (
        linear_preprocessor.named_transformers_["cat"].named_steps["onehot"]
    )
    baseline_by_category = {
        name: str(categories[0])
        for name, categories in zip(CATEGORICAL_FEATURES, category_encoder.categories_)
    }
    for feature_index in linear_order[:3]:
        name = str(linear_names[feature_index])
        coefficient = float(linear_coefficients[feature_index])
        if name.startswith("cat__"):
            encoded = name[len("cat__"):]
            column = next(
                (category for category in CATEGORICAL_FEATURES if encoded.startswith(category + "_")),
                None,
            )
            baseline = baseline_by_category.get(column, "first category")
            meaning = f"Difference from omitted {column} baseline {baseline}"
        else:
            meaning = "Minutes per one training-set standard deviation of this numeric feature"
        top_linear_rows.append([name, coefficient, meaning])
    add_record(
        "LinearRegression",
        "LinearRegression",
        {},
        None,
        None,
        linear_val_rmse,
        "Linear baseline model; drop-first one-hot encoding.",
    )

    # KNN: odd k values 3..31, five-fold shuffled CV, fit only on the ETA fit subset.
    knn_values = list(range(3, 32, 2))
    knn_search = GridSearchCV(
        make_pipeline(KNeighborsRegressor(), freq_counts, drop_first=True),
        param_grid={"model__n_neighbors": knn_values},
        scoring=CV_SCORING,
        cv=cv5,
        refit=False,
        n_jobs=1,
        return_train_score=False,
    )
    knn_search.fit(x_fit, y_fit)
    knn_results = knn_search.cv_results_
    knn_cv_rows: list[list[object]] = []
    knn_candidates: list[dict[str, object]] = []
    for index, k in enumerate(knn_values):
        model = KNeighborsRegressor(n_neighbors=k)
        _, validation_rmse = fit_validation(model, drop_first=True)
        cv_mean = float(-knn_results["mean_test_score"][index])
        cv_std = float(knn_results["std_test_score"][index])
        add_record(
            f"KNN_k{k:02d}",
            "KNeighborsRegressor",
            {"n_neighbors": k},
            cv_mean,
            cv_std,
            validation_rmse,
            "Five-fold shuffled CV on the ETA fit subset; fixed holdout validation.",
        )
        knn_cv_rows.append([k, cv_mean, cv_std])
        knn_candidates.append(
            {
                "name": f"KNN (k={k})",
                "model": model,
                "drop_first": True,
                "val_rmse": validation_rmse,
                "cv_mean": cv_mean,
                "cv_std": cv_std,
                "params": {"n_neighbors": k},
            }
        )
    best_knn = min(knn_candidates, key=lambda item: float(item["cv_mean"]))
    knn_search_k = int(best_knn["params"]["n_neighbors"])

    # Regularised models: exhaustive alpha grid, with CV fit on the same fit subset.
    alpha_grid = np.logspace(-3, 3, 8)
    regularisation_tables: dict[str, list[list[object]]] = {}
    regularised_candidates: list[dict[str, object]] = []
    regularisation_specs = [
        ("Ridge", Ridge, {"alpha": alpha_grid}),
        ("Lasso", Lasso, {"alpha": alpha_grid}),
        ("ElasticNet", ElasticNet, {"alpha": alpha_grid}),
    ]
    for family, estimator_class, grid_values in regularisation_specs:
        base_params: dict[str, object] = {"max_iter": 20000}
        if family == "ElasticNet":
            base_params["l1_ratio"] = 0.5
        if family == "Ridge":
            base_params.pop("max_iter")

        def model_factory(alpha, _class=estimator_class, _base=base_params):
            return _class(alpha=float(alpha), **_base)

        search = GridSearchCV(
            make_pipeline(model_factory(alpha=1.0), freq_counts, drop_first=True),
            param_grid={"model__alpha": alpha_grid},
            scoring=CV_SCORING,
            cv=cv5,
            refit=False,
            n_jobs=1,
            return_train_score=False,
        )
        search.fit(x_fit, y_fit)
        rows = evaluate_grid_rows(
            search,
            family,
            "alpha",
            model_factory,
            drop_first=True,
        )
        regularisation_tables[family] = [
            [row["param"], row["cv_mean"], row["cv_std"], row["val_rmse"]]
            for row in rows
        ]
        best_row = min(rows, key=lambda row: float(row["cv_mean"]))
        best_model = model_factory(alpha=best_row["param"])
        candidate, validation_rmse = fit_validation(best_model, drop_first=True)
        regularised_candidates.append(
            {
                "name": family,
                "model": best_model,
                "pipeline": candidate,
                "drop_first": True,
                "val_rmse": validation_rmse,
                "cv_mean": best_row["cv_mean"],
                "cv_std": best_row["cv_std"],
                "params": {"alpha": float(best_row["param"]), **base_params},
            }
        )

    # Report Lasso's exact zero coefficients and names at its CV-selected alpha.
    lasso_candidate = next(item for item in regularised_candidates if item["name"] == "Lasso")
    lasso_pipe = lasso_candidate["pipeline"]
    lasso_coef = lasso_pipe.named_steps["model"].coef_
    lasso_feature_names = lasso_pipe.named_steps["preprocess"].get_feature_names_out()
    lasso_zero_names = [
        str(name) for name, coefficient in zip(lasso_feature_names, lasso_coef)
        if coefficient == 0.0
    ]

    # One randomised search with 20 sampled RF configurations and three-fold CV.
    rf_param_distributions = {
        "model__n_estimators": [40, 60, 80, 100],
        "model__max_depth": [None, 6, 10, 14],
        "model__min_samples_leaf": [1, 2, 4, 8],
        "model__max_features": [0.7, 1.0],
    }
    rf_search = RandomizedSearchCV(
        make_pipeline(
            RandomForestRegressor(random_state=SEED, n_jobs=1, bootstrap=True),
            freq_counts,
            drop_first=False,
        ),
        param_distributions=rf_param_distributions,
        n_iter=20,
        scoring=CV_SCORING,
        cv=KFold(n_splits=3, shuffle=True, random_state=SEED),
        random_state=SEED,
        refit=False,
        n_jobs=1,
        return_train_score=False,
    )
    rf_search.fit(x_fit, y_fit)
    rf_results = rf_search.cv_results_
    rf_candidates: list[dict[str, object]] = []
    rf_search_rows: list[list[object]] = []
    for index, params in enumerate(rf_results["params"]):
        model_params = {
            key.removeprefix("model__"): value for key, value in params.items()
        }
        model = RandomForestRegressor(
            **model_params,
            random_state=SEED,
            n_jobs=1,
            bootstrap=True,
            oob_score=True,
        )
        candidate_pipe, validation_rmse = fit_validation(model, drop_first=False)
        cv_mean = float(-rf_results["mean_test_score"][index])
        cv_std = float(rf_results["std_test_score"][index])
        run_id = f"RF_{index + 1:02d}"
        add_record(
            run_id,
            "RandomForestRegressor",
            model_params,
            cv_mean,
            cv_std,
            validation_rmse,
            "RandomizedSearchCV sample; three-fold CV on fit subset; validation on fixed holdout.",
        )
        rf_search_rows.append([index + 1, params_json(model_params), cv_mean, cv_std, validation_rmse])
        rf_candidates.append(
            {
                "name": f"RandomForest config {index + 1}",
                "model": model,
                "pipeline": candidate_pipe,
                "drop_first": False,
                "val_rmse": validation_rmse,
                "cv_mean": cv_mean,
                "cv_std": cv_std,
                "params": model_params,
                "search_index": index,
            }
        )
    best_rf = min(rf_candidates, key=lambda item: float(item["cv_mean"]))
    rf_val_pipe = best_rf["pipeline"]
    rf_val_pred = rf_val_pipe.predict(x_val)
    rf_model = rf_val_pipe.named_steps["model"]
    rf_oob_r2 = float(rf_model.oob_score_)
    rf_validation_r2 = float(r2_score(y_val, rf_val_pred))
    rf_feature_names = rf_val_pipe.named_steps["preprocess"].get_feature_names_out()
    rf_impurity = rf_model.feature_importances_
    rf_impurity_order = np.argsort(rf_impurity)[::-1][:5]
    rf_impurity_rows = [
        [str(rf_feature_names[i]), float(rf_impurity[i])]
        for i in rf_impurity_order
    ]
    rf_permutation = permutation_importance(
        rf_val_pipe,
        x_val,
        y_val,
        scoring="r2",
        n_repeats=5,
        random_state=SEED,
        n_jobs=1,
    )
    rf_perm_order = np.argsort(rf_permutation.importances_mean)[::-1][:5]
    rf_perm_rows = [
        [str(x_val.columns[i]), float(rf_permutation.importances_mean[i]), float(rf_permutation.importances_std[i])]
        for i in rf_perm_order
    ]

    # XGBoost early stopping on the same fixed validation split.
    xgb_preprocessor = make_preprocessor(drop_first=False)
    xgb_fit_features = build_features(x_fit, freq_counts)
    xgb_val_features = build_features(x_val, freq_counts)
    xgb_fit_matrix = xgb_preprocessor.fit_transform(xgb_fit_features, y_fit)
    xgb_val_matrix = xgb_preprocessor.transform(xgb_val_features)
    xgb_early_params = {
        "n_estimators": 800,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "reg_lambda": 1.0,
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
        "early_stopping_rounds": 30,
        "random_state": SEED,
        "n_jobs": 4,
    }
    xgb_early = XGBRegressor(**xgb_early_params)
    xgb_early.fit(
        xgb_fit_matrix,
        y_fit,
        eval_set=[(xgb_val_matrix, y_val)],
        verbose=False,
    )
    xgb_best_iteration = int(xgb_early.best_iteration)
    xgb_val_pred = xgb_early.predict(xgb_val_matrix)
    xgb_val_rmse = rmse(y_val, xgb_val_pred)
    xgb_final_params = {key: value for key, value in xgb_early_params.items() if key != "early_stopping_rounds"}
    xgb_final_params["n_estimators"] = xgb_best_iteration + 1
    xgb_model = XGBRegressor(**xgb_final_params)
    xgb_candidate = {
        "name": "XGBoost early-stopped",
        "model": xgb_model,
        "drop_first": False,
        "val_rmse": xgb_val_rmse,
        "cv_mean": None,
        "cv_std": None,
        "params": {**xgb_final_params, "best_iteration": xgb_best_iteration},
    }
    add_record(
        "XGBoost_early_stop",
        "XGBRegressor",
        xgb_candidate["params"],
        None,
        None,
        xgb_val_rmse,
        "Fit on ETA fit subset; early stopping evaluated on the fixed ETA validation split.",
    )

    # Candidate set selection uses validation RMSE only; the Part A test remains untouched.
    candidate_specs = [
        {
            "name": "LinearRegression",
            "model": LinearRegression(),
            "drop_first": True,
            "val_rmse": linear_val_rmse,
            "cv_mean": None,
            "cv_std": None,
            "params": {},
        },
        best_knn,
        *regularised_candidates,
        best_rf,
        xgb_candidate,
    ]
    candidate_rows = [
        [item["name"], item["val_rmse"], item["cv_mean"], item["cv_std"], params_json(item["params"])]
        for item in candidate_specs
    ]
    selected = min(candidate_specs, key=lambda item: float(item["val_rmse"]))

    # Refit the one selected model on all Part A training rows, then touch test once.
    final_pipeline = make_pipeline(
        selected["model"],
        freq_counts,
        drop_first=bool(selected["drop_first"]),
    )
    final_pipeline.fit(x_train, y_train)
    test_prediction = final_pipeline.predict(x_test)
    baseline_prediction = np.full(len(y_test), float(y_train.mean()))
    baseline_test_rmse = rmse(y_test, baseline_prediction)
    final_test_rmse = rmse(y_test, test_prediction)
    final_test_mae = float(mean_absolute_error(y_test, test_prediction))
    final_test_r2 = float(r2_score(y_test, test_prediction))
    final_residual = y_test.to_numpy() - test_prediction
    residual_mean = float(np.mean(final_residual))
    residual_std = float(np.std(final_residual, ddof=1))
    improvement = float(1.0 - final_test_rmse / baseline_test_rmse)
    success_met = improvement >= 0.30

    # Segment errors use the test set for reporting only, after model selection.
    test_error_frame = test[["city", "distance_km"]].copy()
    test_error_frame["actual"] = y_test.to_numpy()
    test_error_frame["predicted"] = test_prediction
    test_error_frame["residual"] = final_residual
    city_error_rows: list[list[object]] = []
    for city, group in test_error_frame.groupby("city", sort=True):
        city_error_rows.append(
            [city, len(group), rmse(group["actual"], group["predicted"]), float(group["residual"].std(ddof=1))]
        )
    test_error_frame["distance_band"] = pd.cut(
        test_error_frame["distance_km"],
        bins=[-np.inf, 3.0, 7.0, np.inf],
        labels=["short (≤3 km)", "medium (>3–7 km)", "long (>7 km)"],
        include_lowest=True,
    )
    distance_error_rows: list[list[object]] = []
    for band in ["short (≤3 km)", "medium (>3–7 km)", "long (>7 km)"]:
        group = test_error_frame.loc[test_error_frame["distance_band"].astype("string").eq(band)]
        if not group.empty:
            distance_error_rows.append(
                [band, len(group), rmse(group["actual"], group["predicted"]), float(group["residual"].std(ddof=1))]
            )
    missing_distance = test_error_frame.loc[test_error_frame["distance_km"].isna()]
    if not missing_distance.empty:
        distance_error_rows.append(
            [
                "distance missing",
                len(missing_distance),
                rmse(missing_distance["actual"], missing_distance["predicted"]),
                float(missing_distance["residual"].std(ddof=1)),
            ]
        )
    nonmissing_distance_rows = [row for row in distance_error_rows if row[0] != "distance missing"]
    distance_rmse = [float(row[2]) for row in nonmissing_distance_rows]
    distance_residual_std = [float(row[3]) for row in nonmissing_distance_rows]
    widening_rmse = len(distance_rmse) > 1 and all(
        earlier <= later for earlier, later in zip(distance_rmse, distance_rmse[1:])
    )
    widening_std = len(distance_residual_std) > 1 and all(
        earlier <= later for earlier, later in zip(distance_residual_std, distance_residual_std[1:])
    )
    worst_city = max(city_error_rows, key=lambda row: float(row[2]))
    worst_distance = max(nonmissing_distance_rows, key=lambda row: float(row[2]))

    # Save only after final metrics and selection are fixed.
    joblib.dump(final_pipeline, MODEL_PATH, compress=3)
    model_hash = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
    model_size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)

    add_record(
        "FINAL",
        selected["name"],
        selected["params"],
        selected["cv_mean"],
        selected["cv_std"],
        float(selected["val_rmse"]),
        "Selected on the fixed ETA validation split, refit on all Part A training rows; sole test-metric row.",
        test_rmse=final_test_rmse,
        test_mae=final_test_mae,
        test_r2=final_test_r2,
    )
    log_columns = [
        "run_id", "model", "data_version", "params_json", "cv_rmse_mean", "cv_rmse_std",
        "val_rmse", "test_rmse", "test_mae", "test_r2", "notes",
    ]
    pd.DataFrame(experiment_records, columns=log_columns).to_csv(LOG_PATH, index=False)

    leakage_rows = [
        ["order_id", "Excluded", "Unique order key; never a predictive input."],
        ["customer_id", "Excluded", "Direct customer identifier; no customer-level feature is needed for this ETA model."],
        ["restaurant_id", "Raw ID excluded; derived count kept", "Restaurant identity is not treated as a numeric magnitude; training frequency and catalog attributes are derived instead."],
        ["order_ts", "Raw value transformed", "Only hour, peak-hour, and cyclical hour features are retained."],
        ["city", "Kept", "Known at order time and useful for local operating conditions."],
        ["items", "Kept", "Known from the basket at order time."],
        ["order_value_inr", "Kept", "Known from the basket at order time."],
        ["distance_km", "Kept", "Known from the delivery address and restaurant location."],
        ["prep_time_min", "Excluded", "This is realised kitchen prep duration; use the restaurant's historical average prep estimate instead."],
        ["rider_load", "Kept with timing assumption", "Known at the scoring moment after rider assignment; the serving contract assumes that timing."],
        ["weather", "Kept", "Current weather is available at the ETA scoring moment."],
        ["payment_mode", "Kept", "Selected by the customer before the ETA is shown."],
        ["promo_used", "Kept", "Known when the order is placed."],
        ["delivery_time_min", "Excluded", "The ETA prediction target."],
        ["cancelled", "Excluded", "A future outcome and a different Part B target."],
        ["refund_issued", "Excluded", "Post-outcome field; direct leakage from order resolution."],
    ]

    k_table_rows = [[row[0], row[1], row[2]] for row in knn_cv_rows]
    reg_tables = {
        family: md_table(["Alpha", "Mean 5-fold CV RMSE", "Fold SD", "Validation RMSE"], rows)
        for family, rows in regularisation_tables.items()
    }
    rf_top_cv_index = int(best_rf["search_index"])
    rf_best_cv_mean = float(-rf_results["mean_test_score"][rf_top_cv_index])
    rf_best_cv_std = float(rf_results["std_test_score"][rf_top_cv_index])
    final_reduction_pct = 100 * improvement
    baseline_business_text = (
        f"The selected model's test MAE is {final_test_mae:.2f} minutes; its test RMSE is {final_test_rmse:.2f} minutes, which penalises large misses more heavily."
    )
    spread_text = (
        "Both RMSE and residual spread rise monotonically across the short, medium, and long distance bands."
        if widening_rmse and widening_std
        else "The distance bands do not show a monotonic increase in both RMSE and residual spread; distance alone does not explain the error pattern."
    )
    limitations = (
        f"The largest city-level test RMSE is in {worst_city[0]} ({float(worst_city[2]):.2f} minutes), so the overall score hides local variation. "
        f"The highest-RMSE non-missing distance band is {worst_distance[0]} ({float(worst_distance[2]):.2f} minutes); the model also relies on synthetic features and the stated rider-assignment timing assumption."
    )

    report = [
        "# Part B — Stage 1: Delivery-Time (ETA) Regression",
        "",
        "## Problem framing and success criterion",
        "",
        "Predict `delivery_time_min` in minutes when showing an order ETA. This is a supervised regression problem. The baseline predicts the mean delivery time in `data/train.csv` for every order. The target is at least a 30% reduction in held-out test RMSE relative to that baseline.",
        "",
        f"Baseline test RMSE: **{baseline_test_rmse:.2f} minutes**. Selected model: **{selected['name']}**. Final test RMSE: **{final_test_rmse:.2f} minutes**; MAE: **{final_test_mae:.2f} minutes**; R²: **{final_test_r2:.4f}**. Test RMSE reduction relative to baseline: **{final_reduction_pct:.1f}%** — {'meets' if success_met else 'does not meet'} the 30% target.",
        "",
        "## Feature engineering and leakage register",
        "",
        "`src/features.py::build_features(df, freq_counts)` joins restaurant catalog data; extracts hour, 19–21 peak-hour, sine/cosine hour, training-order frequency by restaurant, distance×rain interaction, and short/medium/long distance band. Restaurant frequency counts are calculated once from the full Part A training split without using a target. Every ETA pipeline begins with `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})`, so the same transform and saved frequency dictionary travel with the fitted pipeline.",
        "",
        "Numeric features are median-imputed and scaled; categorical features are most-frequent-imputed and one-hot encoded with unknown categories ignored. Linear-family models use `drop='first'`; tree models retain all one-hot categories. The linear design matrix including an intercept had rank "
        f"**{rank}** of **{expected_rank}** columns, confirming full column rank.",
        "",
        "At scoring time, `rider_load` is assumed to be known after a rider is assigned. Actual `prep_time_min` is excluded because it is realised during preparation; the joined restaurant `avg_prep_min` is used as the available historical prep estimate.",
        "",
        md_table(["orders.csv column", "Decision", "Reason"], leakage_rows),
        "",
        "## Linear, distance-based, and regularised models",
        "",
        "The linear model's three largest coefficients by absolute magnitude are below. Numeric coefficients are minutes per one training-set standard deviation because those columns are scaled; one-hot coefficients are differences from the named omitted baseline.",
        "",
        md_table(["Feature", "Coefficient (minutes)", "Interpretation"], top_linear_rows),
        "",
        f"KNN used shuffled 5-fold CV (seed 42) over odd k values from 3 through 31 on the ETA fit subset. The CV-selected k was **{knn_search_k}**.",
        "",
        md_table(["k", "Mean 5-fold CV RMSE", "Fold SD"], k_table_rows),
        "",
        f"Ridge, Lasso, and ElasticNet each searched eight logarithmically spaced alpha values. The CV-selected alphas were Ridge {regularised_candidates[0]['params']['alpha']:.6g}, Lasso {regularised_candidates[1]['params']['alpha']:.6g}, and ElasticNet {regularised_candidates[2]['params']['alpha']:.6g} (l1_ratio=0.5).",
        "",
        "### Ridge alpha grid",
        "",
        reg_tables["Ridge"],
        "",
        "### Lasso alpha grid",
        "",
        reg_tables["Lasso"],
        "",
        "### ElasticNet alpha grid",
        "",
        reg_tables["ElasticNet"],
        "",
        f"At its chosen alpha, Lasso set **{len(lasso_zero_names)} coefficients exactly to zero**: {', '.join(lasso_zero_names) if lasso_zero_names else 'none'}. A zeroed dummy means the model found no fitted difference from its omitted category. Ridge shrinks coefficients toward zero but, with a positive penalty, generally does not set them exactly to zero.",
        "",
        "## Tree ensembles and tuning",
        "",
        f"The random forest randomized search sampled 20 configurations and used three-fold shuffled CV (seed 42) on the ETA fit subset. Its CV-selected configuration was `{params_json(best_rf['params'])}`; its best-search mean CV RMSE was {rf_best_cv_mean:.2f} (fold SD {rf_best_cv_std:.2f}). The selected forest was refit on the 80% fit portion with out-of-bag scoring enabled.",
        "",
        md_table(["Fit", "R²"], [["Random forest out-of-bag", rf_oob_r2], ["Same forest on fixed ETA validation split", rf_validation_r2]]),
        "",
        f"XGBoost used the same fixed ETA validation split for early stopping; best iteration (zero-based): **{xgb_best_iteration}**. Its validation RMSE was {xgb_val_rmse:.2f} minutes. Early stopping was not run inside cross-validation.",
        "",
        "### Random-forest feature importance",
        "",
        md_table(["Feature (transformed)", "Impurity importance"], rf_impurity_rows),
        "",
        md_table(["Feature (raw input)", "Mean permutation importance (R² drop)", "Repeat SD"], rf_perm_rows),
        "",
        "Impurity importance can favour features with many possible split points; permutation importance measures validation-score change after shuffling and can distribute credit across correlated inputs. The rankings therefore need not match.",
        "",
        "## Validation, selection, and experiment tracking",
        "",
        "A single 80/20 ETA validation split (random_state=42, taken only from `data/train.csv`) was reused for every validation score, the random-forest OOB comparison, and XGBoost early stopping. Five-fold CV used shuffled folds with seed 42 for KNN and the regularised linear models; the RF random search used three folds to keep the 20-configuration search feasible. The validation RMSE selected the final family/configuration. The Part A test set was not used for tuning or model choice and was scored only after the selected pipeline was refit on all Part A training rows.",
        "",
        f"`experiments/experiment_log.csv` contains **{len(experiment_records)} rows** and the SHA-256 of `data/train.csv` in every `data_version` field. Ridge uses exhaustive grid search; RF uses a 20-sample randomized search. Only the `FINAL` row contains test RMSE, MAE, and R²; all other test-metric cells are blank. The validation-selected candidate summary is:",
        "",
        md_table(["Candidate", "Validation RMSE", "CV RMSE mean", "CV RMSE SD", "Parameters"], candidate_rows),
        "",
        "## Test residual and segment analysis",
        "",
        f"On the held-out test set, residual = actual − predicted has mean **{residual_mean:.2f} minutes** and sample standard deviation **{residual_std:.2f} minutes**. {baseline_business_text}",
        "",
        "### RMSE by city",
        "",
        md_table(["City", "Orders", "RMSE (minutes)", "Residual SD (minutes)"], city_error_rows),
        "",
        "### RMSE by distance band",
        "",
        "Bands are short (≤3 km), medium (>3 and ≤7 km), and long (>7 km). Orders with missing distance are excluded from those bands and shown separately.",
        "",
        md_table(["Distance segment", "Orders", "RMSE (minutes)", "Residual SD (minutes)"], distance_error_rows),
        "",
        spread_text,
        "",
        "Limitations: " + limitations,
        "",
        "## Saved artefact",
        "",
        f"Saved the selected fitted pipeline to `models/eta_pipeline.joblib` ({model_size_mb:.2f} MB; limit 25 MB). SHA-256: `{model_hash}`. The first pipeline step is `build_features`, including the training-set restaurant-frequency counts. A model file must never be loaded from an untrusted source.",
        "",
    ]
    REPORT_PATH.write_text("\n".join(report), encoding="utf-8")

    print(f"selected model: {selected['name']}")
    print(f"baseline test RMSE: {baseline_test_rmse:.4f}")
    print(f"final test RMSE/MAE/R2: {final_test_rmse:.4f}/{final_test_mae:.4f}/{final_test_r2:.4f}")
    print(f"test RMSE reduction vs baseline: {final_reduction_pct:.2f}% (target met: {success_met})")
    print(f"linear design rank: {rank}/{expected_rank}")
    print(f"XGBoost best iteration: {xgb_best_iteration}")
    print(f"experiment rows: {len(experiment_records)}; FINAL test-metric row: 1")
    print(f"ETA pipeline size: {model_size_mb:.3f} MB; SHA-256: {model_hash}")
    print(f"report: {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
