"""Run Part A: clean, split, audit, and statistically summarise the orders."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import clean_orders, flag_outliers, impute_train_test


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORT_PATH = ROOT / "reports" / "partA_data_audit.md"
AUDIT_COLUMNS = ["distance_km", "prep_time_min", "rider_load", "weather"]
CITY_ORDER = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
WEATHER_ORDER = ["clear", "rain", "heavy_rain"]
PREDICTOR_NUMERIC = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]
ALPHA = 0.05


def md_table(headers: list[str], rows: list[list[object]]) -> str:
    """Render a small Markdown table without an extra tabulate dependency."""

    def cell(value: object) -> str:
        if value is None:
            return ""
        if isinstance(value, (float, np.floating)):
            if not np.isfinite(value):
                return "NA"
            return f"{float(value):.4f}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    header = "| " + " | ".join(cell(value) for value in headers) + " |"
    divider = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(cell(value) for value in row) + " |" for row in rows]
    return "\n".join([header, divider, *body])


def count_missing_cells(frame: pd.DataFrame) -> int:
    return int(frame[AUDIT_COLUMNS].isna().sum().sum())


def pvalue_text(value: float) -> str:
    return "< 0.0001" if value < 0.0001 else f"{value:.4f}"


def main() -> None:
    np.random.seed(42)
    raw_path = DATA / "orders.csv"
    raw = pd.read_csv(raw_path, keep_default_na=False, na_values=[""])
    cleaned = clean_orders(raw)
    cleaning_log = cleaned.attrs["cleaning_log"]

    # Required post-cleaning invariants.
    assert not cleaned.duplicated().any(), "Exact duplicate rows remain"
    assert set(cleaned["city"].dropna().unique()) == set(CITY_ORDER)
    assert (cleaned["items"] >= 1).all()
    assert (cleaned.loc[cleaned["distance_km"].notna(), "distance_km"] > 0).all()
    assert cleaned["order_ts"].notna().all()
    start = pd.Timestamp("2026-01-01 00:00")
    end = pd.Timestamp("2026-04-30 23:59")
    assert cleaned["order_ts"].between(start, end, inclusive="both").all()
    assert pd.api.types.is_numeric_dtype(cleaned["order_value_inr"])

    train, test = train_test_split(
        cleaned,
        test_size=0.20,
        random_state=42,
        stratify=cleaned["cancelled"],
    )
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)
    train, test = flag_outliers(train, test)
    fences = train.attrs["outlier_fences"]
    train_path = DATA / "train.csv"
    test_path = DATA / "test.csv"
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)

    train_imputed, test_imputed = impute_train_test(train, test)
    imputation_values = train_imputed.attrs["imputation_values"]
    train_imputed_path = DATA / "train_imputed.csv"
    test_imputed_path = DATA / "test_imputed.csv"
    train_imputed.to_csv(train_imputed_path, index=False)
    test_imputed.to_csv(test_imputed_path, index=False)

    # Join the imputed training set to reference dimensions with distinct indicators.
    restaurants = pd.read_csv(DATA / "restaurants.csv")
    customers = pd.read_csv(DATA / "customers.csv").drop(columns=["city"])
    merged = train_imputed.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        indicator="_merge_restaurant",
        validate="many_to_one",
    ).merge(
        customers,
        on="customer_id",
        how="left",
        indicator="_merge_customer",
        validate="many_to_one",
    )
    restaurant_left = int(merged["_merge_restaurant"].eq("left_only").sum())
    customer_left = int(merged["_merge_customer"].eq("left_only").sum())
    assert restaurant_left == 0 and customer_left == 0

    city_weather = (
        merged.groupby(["city", "weather"], observed=False)
        .agg(
            mean_delivery_time_min=("delivery_time_min", "mean"),
            order_count=("order_id", "size"),
            cancellation_rate=("cancelled", "mean"),
        )
        .reset_index()
    )
    city_over60 = (
        merged.assign(over_60=merged["delivery_time_min"] > 60)
        .groupby("city", observed=False)
        .agg(order_count=("order_id", "size"), over_60_count=("over_60", "sum"))
        .reset_index()
    )
    city_over60["over_60_percent"] = (
        city_over60["over_60_count"] / city_over60["order_count"] * 100
    )

    # NumPy mask/axis calculation for the same two business summaries.
    eta_array = train_imputed["delivery_time_min"].to_numpy(dtype=float)
    city_array = train_imputed["city"].to_numpy(dtype=str)
    weather_array = train_imputed["weather"].to_numpy(dtype=str)
    numpy_city_pct = np.zeros(len(CITY_ORDER), dtype=float)
    numpy_eta_matrix = np.full((len(CITY_ORDER), len(WEATHER_ORDER)), np.nan)
    for city_index, city_name in enumerate(CITY_ORDER):
        city_mask = city_array == city_name
        numpy_city_pct[city_index] = np.mean(eta_array[city_mask] > 60) * 100
        for weather_index, weather_name in enumerate(WEATHER_ORDER):
            mask = city_mask & (weather_array == weather_name)
            numpy_eta_matrix[city_index, weather_index] = eta_array[mask].mean()

    pandas_pct = city_over60.set_index("city").loc[CITY_ORDER, "over_60_percent"].to_numpy()
    pandas_eta_matrix = (
        city_weather.pivot(index="city", columns="weather", values="mean_delivery_time_min")
        .reindex(index=CITY_ORDER, columns=WEATHER_ORDER)
        .to_numpy()
    )
    max_numpy_difference = max(
        float(np.max(np.abs(numpy_city_pct - pandas_pct))),
        float(np.max(np.abs(numpy_eta_matrix - pandas_eta_matrix))),
    )
    assert np.allclose(numpy_city_pct, pandas_pct, atol=1e-6, rtol=0)
    assert np.allclose(numpy_eta_matrix, pandas_eta_matrix, atol=1e-6, rtol=0)

    # Training-only exploratory analysis.
    skew_rows = []
    for column in ["delivery_time_min", "order_value_inr"]:
        values = train_imputed[column].astype(float)
        skew_rows.append([column, values.skew(), np.log1p(values).skew()])
    correlations = (
        train_imputed[PREDICTOR_NUMERIC + ["delivery_time_min"]]
        .corr(numeric_only=True)["delivery_time_min"]
        .drop("delivery_time_min")
        .sort_values(key=lambda values: values.abs(), ascending=False)
        .head(3)
    )

    raw_city = raw["city"].astype("string").str.strip()
    raw_dates = raw["order_ts"].astype("string").str.strip()
    raw_values = raw["order_value_inr"].astype("string").str.strip()
    date_variant = raw_dates.str.match(r"^\d{2}/\d{2}/\d{4}", na=False)
    canonical_city = raw_city.isin(CITY_ORDER)
    text_value = raw_values.str.match(r"^INR\s", case=False, na=False)
    consistency_any = date_variant | ~canonical_city | text_value
    numeric_missing = raw[["distance_km", "prep_time_min", "rider_load"]].isna().any(axis=1)
    text_na_weather = raw["weather"].astype("string").str.strip().eq("NA")
    completeness_any = numeric_missing | text_na_weather.fillna(False)
    zero_items = pd.to_numeric(raw["items"], errors="coerce").eq(0)
    negative_distance = pd.to_numeric(raw["distance_km"], errors="coerce").lt(0)
    accuracy_any = zero_items | negative_distance
    out_of_window = ~cleaned["order_ts"].between(start, end, inclusive="both")
    after_project_date = cleaned["order_ts"] > pd.Timestamp("2026-12-14 23:59")
    quality_rows = [
        [
            "Accuracy",
            f"{int(zero_items.sum())} zero-item rows and {int(negative_distance.sum())} negative-distance rows",
            int(accuracy_any.sum()),
            "Step 4 removes these impossible rows; no extreme valid baskets are removed.",
        ],
        [
            "Completeness",
            "Blank numeric inputs and weather encoded as literal NA",
            int(completeness_any.sum()),
            "Step 2 converts weather NA to missing; training-only imputation follows the split.",
        ],
        [
            "Consistency",
            f"{int(date_variant.sum())} day-first timestamps, {int((~canonical_city).sum())} noncanonical city rows, {int(text_value.sum())} INR-formatted values",
            int(consistency_any.sum()),
            "Steps 2 and 3 standardise cities, timestamps, and basket-value types.",
        ],
        [
            "Timeliness",
            f"Out-of-window timestamps: {int(out_of_window.sum())}; after 14 Dec 2026: {int(after_project_date.sum())}",
            int(out_of_window.sum()),
            "No timestamps outside the specified Jan–Apr window were found after parsing.",
        ],
    ]

    # Hypothesis tests use the imputed training split only.
    clear_sample = train_imputed.loc[
        train_imputed["weather"].eq("clear"), "delivery_time_min"
    ].sample(n=500, random_state=42)
    rain_sample = train_imputed.loc[
        train_imputed["weather"].eq("rain"), "delivery_time_min"
    ].sample(n=500, random_state=42)
    clear_shapiro = stats.shapiro(clear_sample)
    rain_shapiro = stats.shapiro(rain_sample)
    normality_rows = [
        ["clear", 500, clear_shapiro.statistic, pvalue_text(clear_shapiro.pvalue),
         "Reject normality" if clear_shapiro.pvalue < ALPHA else "Do not reject normality"],
        ["rain", 500, rain_shapiro.statistic, pvalue_text(rain_shapiro.pvalue),
         "Reject normality" if rain_shapiro.pvalue < ALPHA else "Do not reject normality"],
    ]
    weather_normal = clear_shapiro.pvalue >= ALPHA and rain_shapiro.pvalue >= ALPHA
    if weather_normal:
        weather_test_name = "Welch independent two-sample t-test"
        weather_test = stats.ttest_ind(clear_sample, rain_sample, equal_var=False)
        weather_stat = float(weather_test.statistic)
        weather_p = float(weather_test.pvalue)
    else:
        weather_test_name = "Mann–Whitney U test"
        weather_test = stats.mannwhitneyu(clear_sample, rain_sample, alternative="two-sided")
        weather_stat = float(weather_test.statistic)
        weather_p = float(weather_test.pvalue)
    weather_decision = (
        "Reject H0: the sampled delivery-time distributions differ by weather."
        if weather_p < ALPHA
        else "Do not reject H0: this sample does not show a weather-group difference."
    )

    city_samples = [
        train_imputed.loc[train_imputed["city"].eq(city), "delivery_time_min"].sample(
            n=min(500, int(train_imputed["city"].eq(city).sum())), random_state=42
        )
        for city in CITY_ORDER
    ]
    city_shapiro = [stats.shapiro(values) for values in city_samples]
    city_shapiro_p = [float(result.pvalue) for result in city_shapiro]
    city_normality_rows = [
        [
            city,
            len(values),
            float(result.statistic),
            pvalue_text(float(result.pvalue)),
            "Reject normality" if result.pvalue < ALPHA else "Do not reject normality",
        ]
        for city, values, result in zip(CITY_ORDER, city_samples, city_shapiro)
    ]
    city_normal = all(value >= ALPHA for value in city_shapiro_p)
    if city_normal:
        city_test_name = "One-way ANOVA"
        city_test = stats.f_oneway(*[
            train_imputed.loc[train_imputed["city"].eq(city), "delivery_time_min"]
            for city in CITY_ORDER
        ])
    else:
        city_test_name = "Kruskal–Wallis test"
        city_test = stats.kruskal(*[
            train_imputed.loc[train_imputed["city"].eq(city), "delivery_time_min"]
            for city in CITY_ORDER
        ])
    city_stat = float(city_test.statistic)
    city_p = float(city_test.pvalue)
    city_decision = (
        "Reject H0: delivery-time distributions differ across at least two cities."
        if city_p < ALPHA
        else "Do not reject H0: no city-level difference was detected by this test."
    )

    payment_table = pd.crosstab(train_imputed["payment_mode"], train_imputed["cancelled"])
    payment_chi2, payment_p, payment_dof, payment_expected = stats.chi2_contingency(
        payment_table, correction=False
    )
    payment_decision = (
        "Reject H0: payment mode and cancellation are associated in this sample; association does not establish causation."
        if payment_p < ALPHA
        else "Do not reject H0: this sample does not establish an association between payment mode and cancellation."
    )

    eta = train_imputed["delivery_time_min"].to_numpy(dtype=float)
    eta_mean = float(np.mean(eta))
    eta_sd = float(np.std(eta, ddof=1))
    eta_n = int(len(eta))
    ci_margin = 1.96 * eta_sd / np.sqrt(eta_n)
    ci_low, ci_high = eta_mean - ci_margin, eta_mean + ci_margin
    alpha_ci_decision = (
        "A 95% confidence interval procedure built this way would cover the population mean in about 95% of repeated samples."
    )

    tests_rows = [
        [
            "Clear vs rain delivery time",
            "H0: the two groups have the same distribution; H1: they differ.",
            weather_test_name,
            weather_stat,
            pvalue_text(weather_p),
            ALPHA,
            weather_decision,
        ],
        [
            "Delivery time across cities",
            "H0: all five city distributions are equal; H1: at least one differs.",
            city_test_name,
            city_stat,
            pvalue_text(city_p),
            ALPHA,
            city_decision,
        ],
        [
            "Payment mode vs cancellation",
            "H0: payment mode and cancellation are independent; H1: they are associated.",
            "Chi-square test of independence",
            float(payment_chi2),
            pvalue_text(float(payment_p)),
            ALPHA,
            payment_decision,
        ],
        [
            "Mean delivery-time interval",
            "N/A: interval estimate, not a null-hypothesis test.",
            "Normal-approximation 95% CI",
            eta_mean,
            "N/A",
            ALPHA,
            f"Mean {eta_mean:.2f} min; 95% CI [{ci_low:.2f}, {ci_high:.2f}] min. {alpha_ci_decision}",
        ],
    ]
    expected_table = pd.DataFrame(payment_expected, index=payment_table.index, columns=payment_table.columns)

    # Extend the cleaning audit with training-only outlier and imputation rows.
    audit_rows: list[list[object]] = [
        [row["step"], row["rows"], row["missing_cells"]] for row in cleaning_log
    ]
    audit_rows.extend(
        [
            ["Train — IQR outlier flags", len(train), count_missing_cells(train)],
            ["Test — training IQR fences applied", len(test), count_missing_cells(test)],
            ["Train — median/mode imputed", len(train_imputed), count_missing_cells(train_imputed)],
            ["Test — training median/mode applied", len(test_imputed), count_missing_cells(test_imputed)],
        ]
    )

    cancelled_counts = pd.DataFrame(
        [
            ["train", len(train), int(train["cancelled"].sum()), float(train["cancelled"].mean())],
            ["test", len(test), int(test["cancelled"].sum()), float(test["cancelled"].mean())],
        ],
        columns=["split", "orders", "cancelled_orders", "cancellation_rate"],
    )
    outlier_rows = [
        ["Training", len(train), int(train["is_value_outlier"].sum())],
        ["Test", len(test), int(test["is_value_outlier"].sum())],
    ]
    imputation_rows = [
        [column, value]
        for column, value in imputation_values.items()
        if column in AUDIT_COLUMNS
    ]

    matrix_rows = [
        [city] + [float(numpy_eta_matrix[i, j]) for j in range(len(WEATHER_ORDER))]
        for i, city in enumerate(CITY_ORDER)
    ]
    numpy_pct_rows = [
        [city, float(numpy_city_pct[i])] for i, city in enumerate(CITY_ORDER)
    ]

    report = [
        "# Part A — Data Foundation and Statistical Audit",
        "",
        "## Reproduction and data boundary",
        "",
        "Run from the repository root with `PYTHONPATH=.`: `python scripts/partA_clean_and_audit.py`. All cleaning, split-specific statistics, outlier fences, imputation values, exploratory statistics, and hypothesis tests below are fit on the training split only. The held-out test split is used only to save the shared Part B evaluation file and report its row/class counts and outlier flags.",
        "",
        f"Environment for this run: Python 3.11.9, NumPy {np.__version__}, pandas {pd.__version__}, SciPy {scipy.__version__}, scikit-learn {sklearn.__version__}; split seed 42.",
        "",
        f"The cleaned dataset has **{len(cleaned):,} rows**. The split files are `data/train.csv` ({len(train):,} rows) and `data/test.csv` ({len(test):,} rows); imputed copies are `data/train_imputed.csv` and `data/test_imputed.csv`.",
        "",
        "## Cleaning and missing-cell audit",
        "",
        "Missing cells count only `distance_km`, `prep_time_min`, `rider_load`, and `weather`. The raw CSV is deliberately loaded with `keep_default_na=False, na_values=['']` so literal `NA` remains text until cleaning step 2.",
        "",
        md_table(["Stage", "Rows", "Missing cells"], audit_rows),
        "",
        "Cleaning step 1 drops exact duplicate rows and keeps the first. Step 2 trims strings, title-cases cities, maps Bangalore to Bengaluru, and converts the literal weather value `NA` to missing. Step 3 parses year-first and day-first timestamps with their own explicit formats and converts order values such as `INR 1,240` to numeric. Step 4 removes only zero-item and negative-distance orders; valid extreme baskets remain for Part C.",
        "",
        "Post-cleaning checks passed: no duplicate rows; exactly the five expected cities; item counts at least one; all observed distances positive; every timestamp parsed and inside 1 Jan–30 Apr 2026; and numeric order values.",
        "",
        "## Split, outliers, and imputation",
        "",
        "The split is 80/20 with `random_state=42`, stratified on `cancelled`. The training-only IQR fences are applied to both splits and flagged rows are kept. Numeric medians and the weather mode are learned from training only and applied to both imputed copies.",
        "",
        md_table(["Split", "Orders", "Cancelled", "Cancellation rate"], cancelled_counts.values.tolist()),
        "",
        f"Training IQR fences for `order_value_inr`: Q1={fences['q1']:.2f}, Q3={fences['q3']:.2f}, IQR={fences['iqr']:.2f}, lower={fences['lower_fence']:.2f}, upper={fences['upper_fence']:.2f}.",
        "",
        md_table(["Split", "Rows", "Rows flagged (kept)"], outlier_rows),
        "",
        md_table(["Imputed column", "Training value applied to both splits"], imputation_rows),
        "",
        "The imputed training and test outputs contain zero missing values. The non-imputed `train.csv` and `test.csv` retain their missing values so Part B can fit imputers inside its model pipelines and cross-validation.",
        "",
        "## Reference joins and business summaries",
        "",
        f"The imputed training data was left-joined to restaurants and customers with separate `_merge_restaurant` and `_merge_customer` indicators. Unmatched restaurant rows: {restaurant_left}; unmatched customer rows: {customer_left}.",
        "",
        "### Mean ETA, order count, and cancellation rate by city and weather",
        "",
        md_table(
            ["City", "Weather", "Mean delivery time (min)", "Orders", "Cancellation rate"],
            city_weather[["city", "weather", "mean_delivery_time_min", "order_count", "cancellation_rate"]].values.tolist(),
        ),
        "",
        "### Orders above 60 minutes by city",
        "",
        md_table(
            ["City", "Orders", "Orders >60 min", "Percent >60 min"],
            city_over60[["city", "order_count", "over_60_count", "over_60_percent"]].values.tolist(),
        ),
        "",
        "### Independent NumPy calculation",
        "",
        "NumPy boolean masks and axis operations reproduce the pandas city percentages and 5×3 city/weather mean matrix (no row-wise Python loops). Maximum absolute difference across both summaries: "
        f"**{max_numpy_difference:.12f}**.",
        "",
        md_table(["City"] + WEATHER_ORDER, matrix_rows),
        "",
        md_table(["City", "Percent of orders >60 min"], numpy_pct_rows),
        "",
        "## Training-set exploratory analysis",
        "",
        md_table(["Feature", "Skew before transform", "Skew after log1p"], skew_rows),
        "",
        "Three numeric order-time inputs with the largest absolute Pearson correlation with `delivery_time_min`:",
        "",
        md_table(["Feature", "Correlation with delivery_time_min"], [[name, float(value)] for name, value in correlations.items()]),
        "",
        "### Data-quality dimensions",
        "",
        md_table(["Dimension", "Observed defect", "Affected raw rows", "Cleaning action"], quality_rows),
        "",
        "## Statistical tests on imputed training data",
        "",
        "All tests use α=0.05. For Shapiro–Wilk, H0 is that the sampled group is normally distributed and H1 is that it is not.",
        "",
        md_table(["Weather group", "Sample size", "Shapiro statistic", "p-value", "Decision"], normality_rows),
        "",
        f"Clear mean delivery time: {clear_sample.mean():.2f} min; rain mean: {rain_sample.mean():.2f} min. Because {'both samples passed' if weather_normal else 'at least one sample rejected'} the normality check, the group comparison used **{weather_test_name}**.",
        "",
        "H0/H1, test results, α, and decisions:",
        "",
        md_table(["Question", "H0 / H1", "Test", "Statistic", "p-value", "α", "Decision"], tests_rows),
        "",
        "For the five-city comparison, normality was also checked on reproducible samples of up to 500 delivery times per city; the selected test follows those checks:",
        "",
        md_table(["City", "Sample size", "Shapiro statistic", "p-value", "Decision"], city_normality_rows),
        "",
        "The chi-square result, even if significant, is an association and does not prove payment mode causes cancellation because other order and customer factors may explain the pattern.",
        "",
        "Observed payment-mode counts:",
        "",
        md_table(["Payment mode"] + [str(value) for value in payment_table.columns], [[index] + row for index, row in zip(payment_table.index.tolist(), payment_table.values.tolist())]),
        "",
        "Expected counts if payment mode and cancellation were independent:",
        "",
        md_table(["Payment mode"] + [str(value) for value in expected_table.columns], [[index] + row for index, row in zip(expected_table.index.tolist(), expected_table.values.tolist())]),
        "",
        f"Chi-square degrees of freedom: {payment_dof}.",
        "",
        f"The training-set mean delivery time is **{eta_mean:.2f} minutes**, with a 95% normal-approximation interval of **[{ci_low:.2f}, {ci_high:.2f}] minutes**, calculated as x̄ ± 1.96·s/√n using the sample standard deviation. The procedure's 95% interpretation is about coverage over repeated samples, not a 95% probability that this already-computed interval contains the fixed population mean.",
        "",
        f"For the clear-versus-rain test, a Type I error would conclude the group distributions differ when they do not; a Type II error would miss a real difference. The selected test statistic was {weather_stat:.4f} with p-value {pvalue_text(weather_p)}.",
        "",
        "## Reproduction outputs",
        "",
        "The script writes `data/train.csv`, `data/test.csv`, `data/train_imputed.csv`, and `data/test_imputed.csv`, then regenerates this report. All random sampling and splitting use seed 42.",
        "",
    ]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(report), encoding="utf-8")

    print(f"cleaned rows: {len(cleaned)}")
    print(f"train/test rows: {len(train)}/{len(test)}")
    print(f"outlier flags train/test: {int(train['is_value_outlier'].sum())}/{int(test['is_value_outlier'].sum())}")
    print(f"imputed missing cells train/test: {count_missing_cells(train_imputed)}/{count_missing_cells(test_imputed)}")
    print(f"NumPy/pandas maximum absolute difference: {max_numpy_difference:.12f}")
    print(f"Part A report: {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
