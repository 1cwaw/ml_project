"""Shared, training/serving-compatible order feature construction."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "rider_load",
    "promo_used",
    "rating",
    "avg_prep_min",
    "price_tier",
    "hour",
    "peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_order_count",
    "distance_rain_interaction",
]
CATEGORICAL_FEATURES = ["city", "weather", "payment_mode", "cuisine", "distance_band"]
ETA_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@lru_cache(maxsize=1)
def _restaurant_table() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "restaurants.csv")


def build_features(df: pd.DataFrame, freq_counts: dict[int, int]) -> pd.DataFrame:
    """Join restaurant attributes and create ETA inputs from raw order rows.

    ``freq_counts`` must be learned from the training split and is embedded in
    each serialized pipeline by its first FunctionTransformer step.
    """
    frame = df.copy()
    restaurant_columns = [
        "restaurant_id", "cuisine", "rating", "avg_prep_min", "price_tier"
    ]
    if all(column in frame.columns for column in ["cuisine", "rating", "avg_prep_min", "price_tier"]):
        frame = frame.drop(columns=[column for column in restaurant_columns[1:] if column in frame.columns])
    frame = frame.merge(
        _restaurant_table(),
        on="restaurant_id",
        how="left",
        validate="many_to_one",
    )

    timestamps = pd.to_datetime(frame["order_ts"], errors="coerce")
    frame["hour"] = timestamps.dt.hour.astype(float)
    frame["peak_hour"] = timestamps.dt.hour.between(19, 21).astype("int8")
    frame["hour_sin"] = np.sin(2 * np.pi * frame["hour"] / 24.0)
    frame["hour_cos"] = np.cos(2 * np.pi * frame["hour"] / 24.0)
    frame["restaurant_order_count"] = frame["restaurant_id"].map(freq_counts).fillna(0.0)
    is_rain = frame["weather"].isin(["rain", "heavy_rain"]).astype(float)
    frame["distance_rain_interaction"] = frame["distance_km"] * is_rain
    frame["distance_band"] = pd.cut(
        frame["distance_km"],
        bins=[-np.inf, 3.0, 7.0, np.inf],
        labels=["short", "medium", "long"],
        include_lowest=True,
    ).astype("object")
    return frame[ETA_FEATURES].copy()
