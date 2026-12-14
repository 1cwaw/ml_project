"""Cleaning and training-only split utilities for the order dataset."""

from __future__ import annotations

import numpy as np
import pandas as pd


MISSING_AUDIT_COLUMNS = ["distance_km", "prep_time_min", "rider_load", "weather"]


def _audit_row(label: str, frame: pd.DataFrame) -> dict[str, int | str]:
    """Return the row and selected missing-cell counts used in Part A."""
    missing_columns = [c for c in MISSING_AUDIT_COLUMNS if c in frame.columns]
    return {
        "step": label,
        "rows": int(len(frame)),
        "missing_cells": int(frame[missing_columns].isna().sum().sum()),
    }


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the four specified classes of defects in their required order.

    The audit table is attached to ``cleaned.attrs['cleaning_log']`` so callers
    can retain the convenient DataFrame return type while writing the report.
    """
    cleaned = df.copy()
    audit = [_audit_row("Raw input", cleaned)]

    # Step 1: exact duplicate rows only; keep the first occurrence.
    cleaned = cleaned.drop_duplicates(keep="first").copy()
    audit.append(_audit_row("Step 1 — remove exact duplicates", cleaned))

    # Step 2: trim text, canonicalise cities, and turn the literal NA into null.
    for column in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[column] = cleaned[column].map(
            lambda value: value.strip() if isinstance(value, str) else value
        )
    cleaned["city"] = cleaned["city"].astype("string").str.title()
    cleaned["city"] = cleaned["city"].replace({"Bangalore": "Bengaluru"})
    cleaned["weather"] = cleaned["weather"].replace({"NA": np.nan})
    audit.append(_audit_row("Step 2 — standardise strings", cleaned))

    # Step 3: parse each timestamp format explicitly to avoid mixed-format swaps.
    raw_ts = cleaned["order_ts"].astype("string")
    year_first = raw_ts.str.match(r"^\d{4}-", na=False)
    parsed_ts = pd.Series(pd.NaT, index=cleaned.index, dtype="datetime64[ns]")
    parsed_ts.loc[year_first] = pd.to_datetime(
        raw_ts.loc[year_first], format="%Y-%m-%d %H:%M", errors="raise"
    )
    parsed_ts.loc[~year_first] = pd.to_datetime(
        raw_ts.loc[~year_first], format="%d/%m/%Y %H:%M", errors="raise"
    )
    cleaned["order_ts"] = parsed_ts

    value_text = cleaned["order_value_inr"].astype("string")
    value_text = value_text.str.replace(r"^INR\s*", "", regex=True)
    value_text = value_text.str.replace(",", "", regex=False)
    cleaned["order_value_inr"] = pd.to_numeric(value_text, errors="raise")
    for column in ["items", "distance_km", "prep_time_min", "rider_load"]:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="raise")
    audit.append(_audit_row("Step 3 — correct types", cleaned))

    # Step 4: remove only impossible item counts and negative distances.
    impossible = (cleaned["items"] == 0) | (cleaned["distance_km"] < 0)
    cleaned = cleaned.loc[~impossible].copy().reset_index(drop=True)
    audit.append(_audit_row("Step 4 — remove impossible values", cleaned))

    cleaned.attrs["cleaning_log"] = audit
    return cleaned


def flag_outliers(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Flag, but retain, basket values outside training-set IQR fences."""
    q1 = float(train["order_value_inr"].quantile(0.25))
    q3 = float(train["order_value_inr"].quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    train_flagged = train.copy()
    test_flagged = test.copy()
    train_flagged["is_value_outlier"] = (
        (train_flagged["order_value_inr"] < lower)
        | (train_flagged["order_value_inr"] > upper)
    ).astype("int8")
    test_flagged["is_value_outlier"] = (
        (test_flagged["order_value_inr"] < lower)
        | (test_flagged["order_value_inr"] > upper)
    ).astype("int8")
    fences = {
        "q1": q1,
        "q3": q3,
        "iqr": float(iqr),
        "lower_fence": float(lower),
        "upper_fence": float(upper),
    }
    train_flagged.attrs["outlier_fences"] = fences
    test_flagged.attrs["outlier_fences"] = fences
    return train_flagged, test_flagged


def impute_train_test(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit median/mode imputations on train and apply them to both splits."""
    train_imputed = train.copy()
    test_imputed = test.copy()
    imputation_values: dict[str, float | str] = {}

    numeric_columns = train.select_dtypes(include=[np.number]).columns
    for column in numeric_columns:
        median = train[column].median()
        if pd.isna(median):
            raise ValueError(f"Cannot impute {column!r}: training median is missing")
        imputation_values[column] = float(median)
        train_imputed[column] = train_imputed[column].fillna(median)
        test_imputed[column] = test_imputed[column].fillna(median)

    if "weather" in train.columns:
        weather_mode = train["weather"].mode(dropna=True)
        if weather_mode.empty:
            raise ValueError("Cannot impute weather: training mode is missing")
        imputation_values["weather"] = str(weather_mode.iloc[0])
        train_imputed["weather"] = train_imputed["weather"].fillna(weather_mode.iloc[0])
        test_imputed["weather"] = test_imputed["weather"].fillna(weather_mode.iloc[0])

    if train_imputed.isna().any().any() or test_imputed.isna().any().any():
        missing = {
            "train": train_imputed.columns[train_imputed.isna().any()].tolist(),
            "test": test_imputed.columns[test_imputed.isna().any()].tolist(),
        }
        raise AssertionError(f"Imputation left missing values: {missing}")

    train_imputed.attrs["imputation_values"] = imputation_values
    test_imputed.attrs["imputation_values"] = imputation_values
    return train_imputed, test_imputed
