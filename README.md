# Zomato Order Intelligence Platform

This repository is the capstone implementation of a synthetic food-delivery order intelligence system. It will contain the data pipeline, ETA and cancellation models, customer intelligence analyses, a policy support assistant, and a monitored API.

## Data

All source data is synthetic and generated deterministically by `data/generate_data.py` (seed 2026). No real Zomato data, policy, or system is used. The generator requires NumPy and pandas. In the current Windows environment, the verified setup and regeneration commands are:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy pandas
.\.venv\Scripts\python.exe data/generate_data.py
```

The verified run used Python 3.11.9, NumPy 2.4.6, and pandas 3.1.2. It produced 12,400 raw order rows (12,000 unique IDs and 400 exact duplicate rows), 19,694 interactions, 600 tickets, 18 policy documents, and 16 golden questions. The generated files are:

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

The repository and initial data-generation setup are in progress. See [`PROJECT_PROGRESS.md`](PROJECT_PROGRESS.md) for the current handoff status, completed work, blockers, and next actions.
