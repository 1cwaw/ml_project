# Zomato Order Intelligence Platform

This repository is the capstone implementation of a synthetic food-delivery order intelligence system. It will contain the data pipeline, ETA and cancellation models, customer intelligence analyses, a policy support assistant, and a monitored API.

## Data

All source data is synthetic and generated deterministically by `data/generate_data.py` (seed 2026). No real Zomato data, policy, or system is used. The generator requires NumPy and pandas. In the current Windows environment, the verified setup and regeneration commands are:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==2.4.6 pandas==3.1.2 scipy==1.17.1 scikit-learn==1.9.1 xgboost==3.0.5 imbalanced-learn==0.14.2 shap==0.49.1
.\.venv\Scripts\python.exe data/generate_data.py
```

The verified environment uses Python 3.11.9, NumPy 2.4.6, pandas 3.1.2, SciPy 1.17.1, scikit-learn 1.9.1, XGBoost 3.0.5, imbalanced-learn 0.14.2, SHAP 0.49.1, and PyTorch 2.14.1 CPU. The generator produced 12,400 raw order rows (12,000 unique IDs and 400 exact duplicate rows), 19,694 interactions, 600 tickets, 18 policy documents, and 16 golden questions. The generated files are:

| File | Contents |
|---|---|
| `data/orders.csv` | Deliberately dirty order records, including ETA/cancellation targets and a post-outcome `refund_issued` field. |
| `data/restaurants.csv` | Restaurant ID, cuisine, rating, average preparation time, and price tier. |
| `data/customers.csv` | Customer ID, city, monthly order volume, average order value, promotion share, and late-night share. |
| `data/interactions.csv` | User/restaurant ratings from a separate recommendation panel; these `user_id` values are not customer IDs. |
| `data/tickets.csv` | Support ticket text and one of six ticket categories. |
| `data/anomaly_truth.csv` | IDs of the orders with deliberately injected anomalous baskets; use only to evaluate anomaly detectors. |
| `data/help_center.json` | 18 synthetic policy documents. |
| `data/golden_set.json` | 16 support questions with their expected policy document IDs. |

### `orders.csv` data dictionary

| Column | Meaning |
|---|---|
| `order_id` | Order identifier. |
| `customer_id` | Customer key joining to `customers.csv`. |
| `restaurant_id` | Restaurant key joining to `restaurants.csv`. |
| `order_ts` | Order timestamp, stored in two text formats. |
| `city` | Customer city with deliberate case, whitespace, and spelling inconsistencies. |
| `items` | Number of items in the order. |
| `order_value_inr` | Basket value in Indian rupees; some values are formatted as text. |
| `distance_km` | Restaurant-to-customer distance. |
| `prep_time_min` | Kitchen preparation time in minutes. |
| `rider_load` | Number of orders already assigned to the rider. |
| `weather` | Weather category; some missing values are encoded as the text `NA`. |
| `payment_mode` | Payment method. |
| `promo_used` | Whether a promotion was used (0/1). |
| `delivery_time_min` | ETA regression target. |
| `cancelled` | Cancellation-risk classification target (0/1). |
| `refund_issued` | Post-outcome field; potential leakage for order-time prediction. |

## Project status

Parts A, B Stages 1–3, and C are complete. The raw orders have been cleaned and audited; the ETA and cancellation models, neural challenger, customer segments, anomaly analysis, restaurant recommender, and reports are saved. To rerun Part A from the repository root in PowerShell:

```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe scripts/partA_clean_and_audit.py
```

The script prints the cleaned row count, split sizes, outlier counts, zero-missing imputation result, and NumPy/pandas agreement. Details and actual results are in `reports/partA_data_audit.md`. See [`PROJECT_PROGRESS.md`](PROJECT_PROGRESS.md) for the current handoff state and next actions.

To rerun the ETA regression comparison and recreate its model, report, and experiment log:

```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe scripts/partB_eta.py
```

The selected model is Lasso. Its test RMSE was 5.58 minutes versus 14.75 minutes for the training-mean baseline (62.15% lower). See `reports/partB_eta_model.md` and `experiments/experiment_log.csv` for full results.

To rerun cancellation-risk cross-validation, threshold selection, SHAP analysis, and saved artefacts:

```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe scripts/partB_cancel.py
```

The selected classifier is default logistic regression by mean five-fold PR-AUC; its cost threshold is saved in `models/cancel_threshold.json`. Full results are in `reports/partB_cancel_risk.md`.

To install the CPU-only PyTorch build used by the neural challenger, run:

```powershell
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
```

To rerun the PyTorch challenger and regenerate its checkpoint and report:

```powershell
$env:PYTHONPATH = "."
.venv/Scripts/python.exe scripts/partB_neural.py
```

The MLP reuses the Stage 2 threshold and preprocessing. In the recorded run, logistic regression had higher test PR-AUC and lower cost at that threshold; see `reports/partB_neural_challenger.md` for the full comparison.

To rerun Part C customer segmentation, anomaly detection, and collaborative filtering:

```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe scripts/partC_customer_intelligence.py
```

The script regenerates `reports/partC_customer_intelligence.md`. It uses only the supplied deterministic synthetic data; the detector metrics are scored against the planted anomaly labels.
