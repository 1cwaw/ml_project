"""Customer clustering, anomaly scoring, and item-based CF helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def dunn_index(distance_matrix: np.ndarray, labels: np.ndarray) -> float:
    """Compute Dunn index = minimum inter-cluster gap / maximum diameter."""
    labels = np.asarray(labels)
    clusters = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    if len(clusters) < 2:
        return float("nan")
    maximum_diameter = 0.0
    minimum_separation = float("inf")
    for cluster in clusters:
        if len(cluster) > 1:
            diameter = float(np.max(distance_matrix[np.ix_(cluster, cluster)]))
            maximum_diameter = max(maximum_diameter, diameter)
    for i, first in enumerate(clusters):
        for second in clusters[i + 1 :]:
            separation = float(np.min(distance_matrix[np.ix_(first, second)]))
            minimum_separation = min(minimum_separation, separation)
    if maximum_diameter == 0.0:
        return float("inf")
    return minimum_separation / maximum_diameter


def fit_item_model(
    ratings: pd.DataFrame,
    *,
    n_users: int = 3000,
    n_items: int = 80,
) -> dict[str, np.ndarray | float]:
    """Fit user-centered item cosine similarities on supplied ratings only."""
    matrix = np.zeros((n_users, n_items), dtype=np.float64)
    for row in ratings.itertuples(index=False):
        matrix[int(row.user_id) - 1, int(row.restaurant_id) - 1] = float(row.rating)
    observed = matrix > 0
    rating_counts = observed.sum(axis=1)
    user_means = np.full(n_users, float(ratings["rating"].mean()), dtype=np.float64)
    has_ratings = rating_counts > 0
    user_means[has_ratings] = matrix[has_ratings].sum(axis=1) / rating_counts[has_ratings]
    centered = np.zeros_like(matrix)
    user_rows, item_columns = np.where(observed)
    centered[user_rows, item_columns] = matrix[user_rows, item_columns] - user_means[user_rows]
    similarities = cosine_similarity(centered.T)
    global_mean = float(ratings["rating"].mean())
    return {
        "matrix": matrix,
        "observed": observed,
        "rating_counts": rating_counts,
        "user_means": user_means,
        "centered": centered,
        "similarities": similarities,
        "global_mean": global_mean,
    }


def predict_item_rating(
    model: dict[str, np.ndarray | float],
    user_id: int,
    restaurant_id: int,
    *,
    max_neighbors: int = 10,
) -> float:
    """Predict using up to 10 positive-similarity restaurants from that user."""
    matrix = model["matrix"]
    observed = model["observed"]
    user_means = model["user_means"]
    centered = model["centered"]
    similarities = model["similarities"]
    global_mean = float(model["global_mean"])
    user_index = int(user_id) - 1
    item_index = int(restaurant_id) - 1
    if user_index < 0 or user_index >= matrix.shape[0]:
        return global_mean
    if not bool(np.asarray(observed)[user_index].any()):
        return global_mean
    user_rated = np.flatnonzero(np.asarray(observed)[user_index])
    item_sims = np.asarray(similarities)[item_index, user_rated]
    positive_positions = np.flatnonzero(item_sims > 0)
    if len(positive_positions) == 0:
        return float(np.asarray(user_means)[user_index])
    rated_neighbors = user_rated[positive_positions]
    neighbor_sims = item_sims[positive_positions]
    order = sorted(
        range(len(rated_neighbors)),
        key=lambda index: (-float(neighbor_sims[index]), int(rated_neighbors[index]) + 1),
    )[:max_neighbors]
    neighbors = rated_neighbors[order]
    weights = neighbor_sims[order]
    centered_values = np.asarray(centered)[user_index, neighbors]
    denominator = float(np.abs(weights).sum())
    if denominator == 0.0:
        return float(np.asarray(user_means)[user_index])
    return float(np.asarray(user_means)[user_index] + np.sum(weights * centered_values) / denominator)


def score_binary_flags(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float | int]:
    """Return the binary anomaly detection counts and common metrics."""
    truth = np.asarray(truth, dtype=int)
    prediction = np.asarray(prediction, dtype=int)
    true_positives = int(np.sum((truth == 1) & (prediction == 1)))
    flagged = int(np.sum(prediction == 1))
    actual_positive = int(np.sum(truth == 1))
    precision = true_positives / flagged if flagged else 0.0
    recall = true_positives / actual_positive if actual_positive else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "flagged": flagged,
        "true_positives": true_positives,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }
