"""Compare reference and current order distributions."""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

NUMERIC_INPUTS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
WEATHER = ["clear", "rain", "heavy_rain", "missing"]


def drift_flag(psi: float) -> str:
    return "significant drift" if psi > 0.2 else "monitor" if psi >= 0.1 else "no drift"


def psi_from_counts(reference: np.ndarray, current: np.ndarray) -> float:
    expected = reference.astype(float) / reference.sum()
    actual = current.astype(float) / current.sum()
    expected = np.where(expected == 0, 1e-4, expected)
    actual = np.where(actual == 0, 1e-4, actual)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def numeric_drift(reference: pd.Series, current: pd.Series) -> dict:
    ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy()
    cur = pd.to_numeric(current, errors="coerce").dropna().to_numpy()
    quantiles = np.unique(np.quantile(ref, np.linspace(0, 1, 11)))
    if len(quantiles) <= 2:
        edges = np.array([-np.inf, np.inf])
    else:
        edges = np.r_[-np.inf, quantiles[1:-1], np.inf]
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    psi = 0.0 if len(edges) == 2 else psi_from_counts(ref_counts, cur_counts)
    ks = ks_2samp(ref, cur)
    return {"bins": len(edges) - 1, "psi": psi, "ks": float(ks.statistic),
            "p_value": float(ks.pvalue), "flag": drift_flag(psi)}


def weather_drift(reference: pd.Series, current: pd.Series) -> dict:
    ref = reference.fillna("missing").astype(str)
    cur = current.fillna("missing").astype(str)
    ref_counts = np.array([(ref == category).sum() for category in WEATHER])
    cur_counts = np.array([(cur == category).sum() for category in WEATHER])
    psi = psi_from_counts(ref_counts, cur_counts)
    return {"bins": len(WEATHER), "psi": psi, "flag": drift_flag(psi)}


def shifted_test(test: pd.DataFrame) -> pd.DataFrame:
    shifted = test.copy()
    shifted["distance_km"] = shifted["distance_km"] + 4
    target = round(0.25 * len(shifted))
    existing = int((shifted["weather"] == "heavy_rain").sum())
    candidates = shifted.index[shifted["weather"].fillna("missing") != "heavy_rain"].to_numpy()
    selected = np.random.default_rng(42).choice(candidates, size=max(0, target - existing), replace=False)
    shifted.loc[selected, "weather"] = "heavy_rain"
    return shifted


def compare(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    return {
        **{name: numeric_drift(reference[name], current[name]) for name in NUMERIC_INPUTS},
        "weather": weather_drift(reference["weather"], current["weather"]),
    }
