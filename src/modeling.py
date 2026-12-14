"""Shared preprocessing and pipeline builders for ETA and cancellation models."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_features


def make_preprocessor(drop_first: bool) -> ColumnTransformer:
    """Fit numeric and categorical preprocessing only inside a model pipeline."""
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


def make_feature_steps(freq_counts: dict[int, int], drop_first: bool) -> list[tuple[str, object]]:
    """Return the required feature transformer and fitted-preprocessor steps."""
    return [
        (
            "build_features",
            FunctionTransformer(
                build_features,
                kw_args={"freq_counts": freq_counts},
                validate=False,
            ),
        ),
        ("preprocess", make_preprocessor(drop_first=drop_first)),
    ]


def make_model_pipeline(
    model,
    freq_counts: dict[int, int],
    *,
    drop_first: bool,
    sampler=None,
):
    """Build a train/serve pipeline, optionally sampling only during fit.

    An imbalanced-learn pipeline skips the sampler during predict/inference.
    """
    steps = make_feature_steps(freq_counts, drop_first=drop_first)
    if sampler is not None:
        from imblearn.pipeline import Pipeline as ImbalancedPipeline

        steps.append(("sampler", sampler))
        steps.append(("model", model))
        return ImbalancedPipeline(steps=steps)
    steps.append(("model", model))
    return Pipeline(steps=steps)
