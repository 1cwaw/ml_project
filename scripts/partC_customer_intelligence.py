"""Run Part C: segmentation, anomaly detection, and restaurant recommendations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import pairwise_distances
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.customer_intelligence import dunn_index, fit_item_model, predict_item_rating, score_binary_flags


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
REPORT_PATH = REPORTS / "partC_customer_intelligence.md"
SEED = 42
CUSTOMER_FEATURES = [
    "monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"
]
ANOMALY_FEATURES = [
    "items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"
]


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


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(actual.astype(float) - predicted.astype(float)))))


def main() -> None:
    np.random.seed(SEED)
    REPORTS.mkdir(exist_ok=True)

    # Customer segmentation: standardize only the four behavioral variables.
    customers = pd.read_csv(DATA / "customers.csv")
    customer_scaler = StandardScaler()
    customer_array = customer_scaler.fit_transform(customers[CUSTOMER_FEATURES])
    customer_distances = pairwise_distances(customer_array, metric="euclidean", n_jobs=1)
    k_results: dict[int, dict[str, object]] = {}
    k_rows: list[list[object]] = []
    for k in range(2, 8):
        model = KMeans(n_clusters=k, n_init=10, random_state=SEED)
        labels = model.fit_predict(customer_array)
        dunn = dunn_index(customer_distances, labels)
        k_results[k] = {"model": model, "labels": labels, "wcss": float(model.inertia_), "dunn": dunn}
        k_rows.append([k, float(model.inertia_), dunn])

    chosen_k = 3
    chosen_model = k_results[chosen_k]["model"]
    chosen_labels = np.asarray(k_results[chosen_k]["labels"], dtype=int)
    profiles = customers[CUSTOMER_FEATURES].copy()
    profiles["cluster"] = chosen_labels
    profile_means = profiles.groupby("cluster")[CUSTOMER_FEATURES].mean()
    profile_sizes = profiles.groupby("cluster").size()

    # Give clusters names by measured behavioral signatures, not arbitrary label IDs.
    promo_cluster = int(profile_means["promo_share"].idxmax())
    remaining_clusters = [cluster for cluster in profile_means.index if int(cluster) != promo_cluster]
    late_cluster = int(profile_means.loc[remaining_clusters, "late_night_share"].idxmax())
    last_cluster = next(int(cluster) for cluster in profile_means.index if int(cluster) not in {promo_cluster, late_cluster})
    segment_names = {
        promo_cluster: "Promotion-led frequent diners",
        late_cluster: "Late-night premium diners",
        last_cluster: "Occasional value seekers",
    }
    segment_actions = {
        promo_cluster: "Use targeted, spend-threshold promotions to retain frequency while controlling discount cost.",
        late_cluster: "Protect late-night restaurant and rider capacity; test premium late-night bundles.",
        last_cluster: "Use low-cost reactivation and value bundles instead of broad recurring discounts.",
    }
    segment_rows: list[list[object]] = []
    for cluster in profile_means.index:
        cluster_id = int(cluster)
        mean_values = [float(profile_means.loc[cluster, feature]) for feature in CUSTOMER_FEATURES]
        segment_rows.append(
            [
                cluster_id,
                segment_names[cluster_id],
                int(profile_sizes.loc[cluster]),
                *mean_values,
                segment_actions[cluster_id],
            ]
        )

    pca = PCA()
    pca.fit(customer_array)
    explained = pca.explained_variance_ratio_
    components_95 = int(np.searchsorted(np.cumsum(explained), 0.95, side="left") + 1)
    centroid_coordinates = pca.transform(chosen_model.cluster_centers_)[:, :2]
    centroid_rows = [
        [
            int(cluster),
            segment_names[int(cluster)],
            float(centroid_coordinates[int(cluster), 0]),
            float(centroid_coordinates[int(cluster), 1]),
        ]
        for cluster in range(chosen_k)
    ]
    pca_rows = [[index + 1, float(value), float(np.cumsum(explained)[index])] for index, value in enumerate(explained)]

    # Anomaly detection: use the shared cleaned train+test orders, median-imputed over this corpus.
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    cleaned_orders = pd.concat([train, test], ignore_index=True).sort_values("order_id").reset_index(drop=True)
    assert cleaned_orders["order_id"].is_unique
    anomaly_truth = set(pd.read_csv(DATA / "anomaly_truth.csv")["order_id"].astype(int))
    anomaly_y = cleaned_orders["order_id"].astype(int).isin(anomaly_truth).astype(int).to_numpy()
    anomaly_matrix = cleaned_orders[ANOMALY_FEATURES].copy()
    anomaly_medians = anomaly_matrix.median(numeric_only=True)
    anomaly_matrix = anomaly_matrix.fillna(anomaly_medians)
    assert not anomaly_matrix.isna().any().any()

    value = cleaned_orders["order_value_inr"].to_numpy(dtype=float)
    value_mean = float(np.mean(value))
    value_std = float(np.std(value, ddof=0))
    z_prediction = (np.abs((value - value_mean) / value_std) > 3.0).astype(int)
    value_q1, value_q3 = np.quantile(value, [0.25, 0.75])
    value_iqr = value_q3 - value_q1
    iqr_prediction = ((value < value_q1 - 1.5 * value_iqr) | (value > value_q3 + 1.5 * value_iqr)).astype(int)

    anomaly_method_rows: list[list[object]] = []
    anomaly_models: list[tuple[str, np.ndarray]] = [
        ("Order-value z-score (|z| > 3)", z_prediction),
        ("Order-value IQR fence", iqr_prediction),
    ]
    for contamination in [0.005, 0.01, 0.02]:
        forest = IsolationForest(contamination=contamination, random_state=SEED)
        isolation_prediction = (forest.fit_predict(anomaly_matrix) == -1).astype(int)
        anomaly_models.append((f"Isolation Forest ({contamination:.3f})", isolation_prediction))
    for name, prediction in anomaly_models:
        scores = score_binary_flags(anomaly_y, prediction)
        anomaly_method_rows.append(
            [name, scores["flagged"], scores["true_positives"], scores["precision"], scores["recall"], scores["f1"]]
        )
    anomaly_skew_train = float(train["order_value_inr"].skew())
    best_detector_row = max(
        anomaly_method_rows,
        key=lambda row: (float(row[5]), float(row[3]), float(row[4])),
    )
    z_scores = score_binary_flags(anomaly_y, z_prediction)
    mask_share = z_scores["flagged"] / len(cleaned_orders)
    if str(best_detector_row[0]).startswith("Isolation Forest"):
        deploy_paragraph = (
            f"Deploy {best_detector_row[0]}: it had the highest F1 ({float(best_detector_row[5]):.3f}) in this comparison, "
            f"with precision {float(best_detector_row[3]):.3f} and recall {float(best_detector_row[4]):.3f}. "
            f"The z-score rule flagged {z_scores['flagged']} rows ({mask_share:.2%}) and found {z_scores['true_positives']} planted anomalies. "
            f"Z-scores can fail under strong skew or when many extremes inflate the mean and standard deviation; Part A's training skew was {anomaly_skew_train:.2f}, so strong right skew is present. "
            "Only about one percent of rows were injected anomalies, so widespread masking by many extremes is limited, though the large baskets still affect the reference mean and spread."
        )
    else:
        deploy_paragraph = (
            f"Deploy {best_detector_row[0]}: it had the highest F1 ({float(best_detector_row[5]):.3f}) in this comparison, "
            f"with precision {float(best_detector_row[3]):.3f} and recall {float(best_detector_row[4]):.3f}. "
            f"The z-score rule flagged {z_scores['flagged']} rows ({mask_share:.2%}) and found {z_scores['true_positives']} planted anomalies. "
            f"Z-scores can fail under strong skew or when many extremes inflate the mean and standard deviation; Part A's training skew was {anomaly_skew_train:.2f}, so strong right skew is present. "
            "Only about one percent of rows were injected anomalies, so widespread masking by many extremes is limited, though the large baskets still affect the reference mean and spread."
        )
    assert len(deploy_paragraph.split()) <= 120

    # Item-based collaborative filtering on the separate 3,000 x 80 rating panel.
    interactions = pd.read_csv(DATA / "interactions.csv")
    rating_train, rating_test = train_test_split(
        interactions, test_size=0.20, random_state=SEED, shuffle=True
    )
    rating_model = fit_item_model(rating_train, n_users=3000, n_items=80)
    actual_test_ratings = rating_test["rating"].to_numpy(dtype=float)
    global_predictions = np.full(len(rating_test), float(rating_model["global_mean"]))
    item_predictions = np.array(
        [
            predict_item_rating(rating_model, int(row.user_id), int(row.restaurant_id))
            for row in rating_test.itertuples(index=False)
        ],
        dtype=float,
    )
    global_rmse = rmse(actual_test_ratings, global_predictions)
    item_rmse = rmse(actual_test_ratings, item_predictions)
    sparsity = 1.0 - len(interactions) / (3000 * 80)

    full_rating_model = fit_item_model(interactions, n_users=3000, n_items=80)
    restaurant_metadata = pd.read_csv(DATA / "restaurants.csv").set_index("restaurant_id")
    full_ratings_by_user = {
        int(user_id): set(group["restaurant_id"].astype(int))
        for user_id, group in interactions.groupby("user_id")
    }
    recommendation_rows: list[list[object]] = []
    for user_id in [1, 2, 3]:
        already_rated = full_ratings_by_user.get(user_id, set())
        candidates: list[tuple[float, int]] = []
        for restaurant_id in range(1, 81):
            if restaurant_id in already_rated:
                continue
            prediction = predict_item_rating(full_rating_model, user_id, restaurant_id)
            candidates.append((prediction, restaurant_id))
        candidates.sort(key=lambda item: (-round(item[0], 6), item[1]))
        for rank, (prediction, restaurant_id) in enumerate(candidates[:5], start=1):
            cuisine = str(restaurant_metadata.loc[restaurant_id, "cuisine"])
            recommendation_rows.append([user_id, rank, restaurant_id, cuisine, prediction])

    wcss2, wcss3, wcss4 = [float(k_results[k]["wcss"]) for k in [2, 3, 4]]
    drop_2_to_3 = wcss2 - wcss3
    drop_3_to_4 = wcss3 - wcss4
    relative_next_drop = drop_3_to_4 / drop_2_to_3 if drop_2_to_3 else float("nan")
    dunn2, dunn3, dunn4 = [float(k_results[k]["dunn"]) for k in [2, 3, 4]]
    elbow_text = (
        f"WCSS drops by {drop_2_to_3:.2f} from K=2 to 3, then by {drop_3_to_4:.2f} from K=3 to 4 "
        f"({relative_next_drop:.1%} of the earlier drop), suggesting diminishing returns after K=3. "
        f"The Dunn index is {dunn3:.4f} at K=3 versus {dunn2:.4f} at K=2 and {dunn4:.4f} at K=4; K=3 is a compact, interpretable compromise across both measures."
    )

    method_sensitivity_rows = [
        row for row in anomaly_method_rows if str(row[0]).startswith("Isolation Forest")
    ]
    report = [
        "# Part C — Customer Intelligence",
        "",
        "## Customer segmentation",
        "",
        "The four behavioral inputs (`monthly_orders`, `avg_order_value_inr`, `promo_share`, and `late_night_share`) were standardized before fitting K-Means. Every model used 10 initializations and random_state=42. Dunn index is minimum distance between any two clusters divided by the largest within-cluster pairwise distance, computed from Euclidean distances in the standardized feature space.",
        "",
        md_table(["K", "Within-cluster sum of squares", "Dunn index"], k_rows),
        "",
        f"**Chosen K=3.** {elbow_text}",
        "",
        "### Segment profiles and actions",
        "",
        md_table(
            ["Cluster", "Business segment", "Customers", "Mean monthly orders", "Mean order value (INR)", "Mean promo share", "Mean late-night share", "Action"],
            segment_rows,
        ),
        "",
        "### PCA on standardized behavior features",
        "",
        md_table(["Component", "Explained-variance ratio", "Cumulative ratio"], pca_rows),
        "",
        f"Components needed for at least 95% variance: **{components_95}**.",
        "",
        md_table(["Cluster", "Business segment", "PC1 centroid", "PC2 centroid"], centroid_rows),
        "",
        "Two-dimensional PCA is a linear projection, so nonlinear structure and some within-segment variation can be hidden even when cluster separation looks clear. The analysis also uses only four synthetic behavior measures and omits customer context such as city, recency, and explicit preferences.",
        "",
        "## Anomaly detection",
        "",
        f"Detection used the {len(cleaned_orders):,} cleaned Part A orders (train and test combined). Missing values in `items`, `order_value_inr`, `distance_km`, `prep_time_min`, and `rider_load` were filled with the corresponding median of this combined cleaned set. `anomaly_truth.csv` supplied the planted positive labels; it was used only for scoring.",
        "",
        md_table(["Method", "Flagged rows", "True positives", "Precision", "Recall", "F1"], anomaly_method_rows[:2] + [row for row in anomaly_method_rows if row[0] == "Isolation Forest (0.010)"]),
        "",
        "### Isolation Forest contamination sensitivity",
        "",
        md_table(["Contamination", "Flagged rows", "True positives", "Precision", "Recall", "F1"], [[row[0].split("(")[1].rstrip(")"), *row[1:]] for row in method_sensitivity_rows]),
        "",
        deploy_paragraph,
        "",
        "## Item-based restaurant recommendation",
        "",
        f"The separate rating panel contains {len(interactions):,} ratings across a 3,000-user × 80-restaurant matrix; sparsity is **{sparsity:.4f}** ({sparsity:.1%}). A random 80/20 rating split with seed 42 was used. User means and centered ratings, item-item cosine similarities, and the item-based test predictions were fitted from the training ratings only.",
        "",
        "Prediction rule: start with the training mean for user u; among restaurants u rated, keep up to 10 with positive cosine similarity to target restaurant i, ordered by descending similarity and then smaller restaurant ID. Add the weighted sum of the user's centered neighbor ratings divided by the sum of absolute similarities. If no positive neighbor exists, use the user's training mean; if the user has no training ratings, use the global training mean. Unrated matrix entries are zero after centering.",
        "",
        md_table(["Predictor", "Test RMSE"], [["Global training-mean predictor", global_rmse], ["Item-based cosine predictor", item_rmse]]),
        "",
        f"The item-based RMSE {'is lower' if item_rmse < global_rmse else 'is not lower'} than the global-mean RMSE. At {sparsity:.1%} sparsity, most user–restaurant pairs are unseen; sharing signal across similar restaurants helps fill gaps that a single global mean cannot distinguish.",
        "",
        "### Top five recommendations (fit on all ratings; already-rated restaurants excluded)",
        "",
        md_table(["User ID", "Rank", "Restaurant ID", "Cuisine", "Predicted rating"], recommendation_rows),
        "",
        "Recommendations are ordered by predicted rating rounded to six decimals, descending; ties use the smaller restaurant ID.",
        "",
        "## Reproduction",
        "",
        "From the repository root, run `PYTHONPATH=. python scripts/partC_customer_intelligence.py`. The script regenerates this report from the committed synthetic source files and Part A split files.",
        "",
    ]
    REPORT_PATH.write_text("\n".join(report), encoding="utf-8")

    print(f"selected K=3; WCSS={wcss3:.2f}; Dunn={dunn3:.4f}")
    print(f"anomaly truth positives: {int(anomaly_y.sum())}; best detector: {best_detector_row[0]} F1={float(best_detector_row[5]):.4f}")
    print(f"rating matrix sparsity: {sparsity:.4f}; global/item RMSE: {global_rmse:.4f}/{item_rmse:.4f}")
    print(f"Part C report: {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
