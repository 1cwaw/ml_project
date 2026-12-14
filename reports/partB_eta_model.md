# Part B — Stage 1: Delivery-Time (ETA) Regression

## Problem framing and success criterion

Predict `delivery_time_min` in minutes when showing an order ETA. This is a supervised regression problem. The baseline predicts the mean delivery time in `data/train.csv` for every order. The target is at least a 30% reduction in held-out test RMSE relative to that baseline.

Baseline test RMSE: **14.75 minutes**. Selected model: **Lasso**. Final test RMSE: **5.58 minutes**; MAE: **4.15 minutes**; R²: **0.8567**. Test RMSE reduction relative to baseline: **62.1%** — meets the 30% target.

## Feature engineering and leakage register

`src/features.py::build_features(df, freq_counts)` joins restaurant catalog data; extracts hour, 19–21 peak-hour, sine/cosine hour, training-order frequency by restaurant, distance×rain interaction, and short/medium/long distance band. Restaurant frequency counts are calculated once from the full Part A training split without using a target. Every ETA pipeline begins with `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})`, so the same transform and saved frequency dictionary travel with the fitted pipeline.

Numeric features are median-imputed and scaled; categorical features are most-frequent-imputed and one-hot encoded with unknown categories ignored. Linear-family models use `drop='first'`; tree models retain all one-hot categories. The linear design matrix including an intercept had rank **31** of **31** columns, confirming full column rank.

At scoring time, `rider_load` is assumed to be known after a rider is assigned. Actual `prep_time_min` is excluded because it is realised during preparation; the joined restaurant `avg_prep_min` is used as the available historical prep estimate.

| orders.csv column | Decision | Reason |
| --- | --- | --- |
| order_id | Excluded | Unique order key; never a predictive input. |
| customer_id | Excluded | Direct customer identifier; no customer-level feature is needed for this ETA model. |
| restaurant_id | Raw ID excluded; derived count kept | Restaurant identity is not treated as a numeric magnitude; training frequency and catalog attributes are derived instead. |
| order_ts | Raw value transformed | Only hour, peak-hour, and cyclical hour features are retained. |
| city | Kept | Known at order time and useful for local operating conditions. |
| items | Kept | Known from the basket at order time. |
| order_value_inr | Kept | Known from the basket at order time. |
| distance_km | Kept | Known from the delivery address and restaurant location. |
| prep_time_min | Excluded | This is realised kitchen prep duration; use the restaurant's historical average prep estimate instead. |
| rider_load | Kept with timing assumption | Known at the scoring moment after rider assignment; the serving contract assumes that timing. |
| weather | Kept | Current weather is available at the ETA scoring moment. |
| payment_mode | Kept | Selected by the customer before the ETA is shown. |
| promo_used | Kept | Known when the order is placed. |
| delivery_time_min | Excluded | The ETA prediction target. |
| cancelled | Excluded | A future outcome and a different Part B target. |
| refund_issued | Excluded | Post-outcome field; direct leakage from order resolution. |

## Linear, distance-based, and regularised models

The linear model's three largest coefficients by absolute magnitude are below. Numeric coefficients are minutes per one training-set standard deviation because those columns are scaled; one-hot coefficients are differences from the named omitted baseline.

| Feature | Coefficient (minutes) | Interpretation |
| --- | --- | --- |
| cat__weather_heavy_rain | 14.2722 | Difference from omitted weather baseline clear |
| num__distance_km | 11.0758 | Minutes per one training-set standard deviation of this numeric feature |
| cat__weather_rain | 6.1432 | Difference from omitted weather baseline clear |

KNN used shuffled 5-fold CV (seed 42) over odd k values from 3 through 31 on the ETA fit subset. The CV-selected k was **11**.

| k | Mean 5-fold CV RMSE | Fold SD |
| --- | --- | --- |
| 3 | 8.3072 | 0.2132 |
| 5 | 7.8163 | 0.1582 |
| 7 | 7.6524 | 0.1856 |
| 9 | 7.5966 | 0.1769 |
| 11 | 7.5690 | 0.1861 |
| 13 | 7.5714 | 0.1929 |
| 15 | 7.5763 | 0.2051 |
| 17 | 7.5954 | 0.2090 |
| 19 | 7.5990 | 0.2140 |
| 21 | 7.6315 | 0.2100 |
| 23 | 7.6481 | 0.2056 |
| 25 | 7.6629 | 0.2024 |
| 27 | 7.6830 | 0.1975 |
| 29 | 7.7117 | 0.2021 |
| 31 | 7.7263 | 0.2088 |

Ridge, Lasso, and ElasticNet each searched eight logarithmically spaced alpha values. The CV-selected alphas were Ridge 0.372759, Lasso 0.00719686, and ElasticNet 0.001 (l1_ratio=0.5).

### Ridge alpha grid

| Alpha | Mean 5-fold CV RMSE | Fold SD | Validation RMSE |
| --- | --- | --- | --- |
| 0.0010 | 5.4259 | 0.1779 | 5.4232 |
| 0.0072 | 5.4259 | 0.1779 | 5.4232 |
| 0.0518 | 5.4259 | 0.1779 | 5.4232 |
| 0.3728 | 5.4259 | 0.1778 | 5.4230 |
| 2.6827 | 5.4259 | 0.1776 | 5.4217 |
| 19.3070 | 5.4315 | 0.1761 | 5.4164 |
| 138.9495 | 5.5572 | 0.1680 | 5.4703 |
| 1000.0000 | 6.1417 | 0.1807 | 5.9031 |

### Lasso alpha grid

| Alpha | Mean 5-fold CV RMSE | Fold SD | Validation RMSE |
| --- | --- | --- | --- |
| 0.0010 | 5.4253 | 0.1778 | 5.4214 |
| 0.0072 | 5.4226 | 0.1771 | 5.4137 |
| 0.0518 | 5.4324 | 0.1744 | 5.4053 |
| 0.3728 | 5.8615 | 0.1624 | 5.7745 |
| 2.6827 | 8.2724 | 0.1824 | 8.2871 |
| 19.3070 | 14.6192 | 0.1734 | 14.3093 |
| 138.9495 | 14.6192 | 0.1734 | 14.3093 |
| 1000.0000 | 14.6192 | 0.1734 | 14.3093 |

### ElasticNet alpha grid

| Alpha | Mean 5-fold CV RMSE | Fold SD | Validation RMSE |
| --- | --- | --- | --- |
| 0.0010 | 5.4256 | 0.1776 | 5.4202 |
| 0.0072 | 5.4325 | 0.1754 | 5.4131 |
| 0.0518 | 5.5976 | 0.1663 | 5.5244 |
| 0.3728 | 6.3564 | 0.1902 | 6.2158 |
| 2.6827 | 10.1915 | 0.2090 | 9.9744 |
| 19.3070 | 14.4863 | 0.1764 | 14.1855 |
| 138.9495 | 14.6192 | 0.1734 | 14.3093 |
| 1000.0000 | 14.6192 | 0.1734 | 14.3093 |

At its chosen alpha, Lasso set **6 coefficients exactly to zero**: num__hour, num__restaurant_order_count, num__distance_rain_interaction, cat__city_Pune, cat__payment_mode_cod, cat__cuisine_Pizza. A zeroed dummy means the model found no fitted difference from its omitted category. Ridge shrinks coefficients toward zero but, with a positive penalty, generally does not set them exactly to zero.

## Tree ensembles and tuning

The random forest randomized search sampled 20 configurations and used three-fold shuffled CV (seed 42) on the ETA fit subset. Its CV-selected configuration was `{"max_depth": 10, "max_features": 0.7, "min_samples_leaf": 2, "n_estimators": 60}`; its best-search mean CV RMSE was 5.97 (fold SD 0.05). The selected forest was refit on the 80% fit portion with out-of-bag scoring enabled.

| Fit | R² |
| --- | --- |
| Random forest out-of-bag | 0.8363 |
| Same forest on fixed ETA validation split | 0.8358 |

XGBoost used the same fixed ETA validation split for early stopping; best iteration (zero-based): **111**. Its validation RMSE was 5.53 minutes. Early stopping was not run inside cross-validation.

### Random-forest feature importance

| Feature (transformed) | Impurity importance |
| --- | --- |
| num__distance_km | 0.5172 |
| num__avg_prep_min | 0.1283 |
| cat__distance_band_long | 0.1033 |
| num__distance_rain_interaction | 0.0667 |
| num__rider_load | 0.0280 |

| Feature (raw input) | Mean permutation importance (R² drop) | Repeat SD |
| --- | --- | --- |
| distance_km | 1.1342 | 0.0165 |
| restaurant_id | 0.2018 | 0.0067 |
| weather | 0.1640 | 0.0063 |
| order_ts | 0.0483 | 0.0034 |
| rider_load | 0.0389 | 0.0019 |

Impurity importance can favour features with many possible split points; permutation importance measures validation-score change after shuffling and can distribute credit across correlated inputs. The rankings therefore need not match.

Permutation importance is calculated on raw pipeline inputs. Shuffling `restaurant_id` also changes the restaurant join attributes and the derived restaurant-frequency feature, so its score reflects those dependent features and is not a numeric effect of the raw ID itself.

## Validation, selection, and experiment tracking

A single 80/20 ETA validation split (random_state=42, taken only from `data/train.csv`) was reused for every validation score, the random-forest OOB comparison, and XGBoost early stopping. Five-fold CV used shuffled folds with seed 42 for KNN and the regularised linear models; the RF random search used three folds to keep the 20-configuration search feasible. The validation RMSE selected the final family/configuration. The Part A test set was not used for tuning or model choice and was scored only after the selected pipeline was refit on all Part A training rows.

`experiments/experiment_log.csv` contains **62 rows** and the SHA-256 of `data/train.csv` in every `data_version` field. Ridge uses exhaustive grid search; RF uses a 20-sample randomized search. Only the `FINAL` row contains test RMSE, MAE, and R²; all other test-metric cells are blank. The validation-selected candidate summary is:

| Candidate | Validation RMSE | CV RMSE mean | CV RMSE SD | Parameters |
| --- | --- | --- | --- | --- |
| LinearRegression | 5.4232 |  |  | {} |
| KNN (k=11) | 7.3613 | 7.5690 | 0.1861 | {"n_neighbors": 11} |
| Ridge | 5.4230 | 5.4259 | 0.1778 | {"alpha": 0.3727593720314938} |
| Lasso | 5.4137 | 5.4226 | 0.1771 | {"alpha": 0.0071968567300115215, "max_iter": 20000} |
| ElasticNet | 5.4202 | 5.4256 | 0.1776 | {"alpha": 0.001, "l1_ratio": 0.5, "max_iter": 20000} |
| RandomForest config 7 | 5.7974 | 5.9657 | 0.0485 | {"max_depth": 10, "max_features": 0.7, "min_samples_leaf": 2, "n_estimators": 60} |
| XGBoost early-stopped | 5.5257 |  |  | {"best_iteration": 111, "colsample_bytree": 0.9, "eval_metric": "rmse", "learning_rate": 0.05, "max_depth": 5, "n_estimators": 112, "n_jobs": 4, "objective": "reg:squarederror", "random_state": 42, "reg_lambda": 1.0, "subsample": 0.9, "tree_method": "hist"} |

## Test residual and segment analysis

On the held-out test set, residual = actual − predicted has mean **0.01 minutes** and sample standard deviation **5.58 minutes**. The selected model's test MAE is 4.15 minutes; its test RMSE is 5.58 minutes, which penalises large misses more heavily.

### RMSE by city

| City | Orders | RMSE (minutes) | Residual SD (minutes) |
| --- | --- | --- | --- |
| Bengaluru | 518 | 5.2842 | 5.2893 |
| Delhi | 450 | 5.4820 | 5.4851 |
| Hyderabad | 426 | 5.4392 | 5.4450 |
| Mumbai | 525 | 5.4286 | 5.4301 |
| Pune | 473 | 6.2533 | 6.2534 |

### RMSE by distance band

Bands are short (≤3 km), medium (>3 and ≤7 km), and long (>7 km). Orders with missing distance are excluded from those bands and shown separately.

| Distance segment | Orders | RMSE (minutes) | Residual SD (minutes) |
| --- | --- | --- | --- |
| short (≤3 km) | 950 | 4.3507 | 4.3511 |
| medium (>3–7 km) | 1021 | 4.9655 | 4.9591 |
| long (>7 km) | 330 | 6.3146 | 6.3202 |
| distance missing | 91 | 14.1592 | 14.1652 |

Both RMSE and residual spread rise monotonically across the short, medium, and long distance bands.

Limitations: The largest city-level test RMSE is in Pune (6.25 minutes), so the overall score hides local variation. The highest-RMSE non-missing distance band is long (>7 km) (6.31 minutes); the model also relies on synthetic features and the stated rider-assignment timing assumption.

## Saved artefact

Saved the selected fitted pipeline to `models/eta_pipeline.joblib` (0.00 MB; limit 25 MB). SHA-256: `7bed10cc390b8f81ec4dcf4016bb5465430089c54dd324e4658c3dd9a3cc6112`. The first pipeline step is `build_features`, including the training-set restaurant-frequency counts. A model file must never be loaded from an untrusted source.
