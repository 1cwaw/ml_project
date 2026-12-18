# Part E — Serving and responsible AI

## Drift

The reference is the training split. Numeric comparisons ignore missing values and use reference quantile bins with duplicate edges removed. Weather includes missing as its own category. PSI thresholds are below 0.1 for no drift, 0.1 through 0.2 for monitoring, and above 0.2 for significant drift.

### Original test split

| Input | Model feature | Bins | PSI | KS | KS p | Flag |
| --- | --- | --- | --- | --- | --- | --- |
| items | yes | 6 | 0.0007 | 0.0080 | 1 | no drift |
| order_value_inr | yes | 10 | 0.0017 | 0.0133 | 0.886 | no drift |
| distance_km | yes | 10 | 0.0031 | 0.0142 | 0.847 | no drift |
| prep_time_min | no | 10 | 0.0030 | 0.0144 | 0.832 | no drift |
| rider_load | yes | 5 | 0.0009 | 0.0048 | 1 | no drift |
| promo_used | yes | 1 | 0.0000 | 0.0080 | 1 | no drift |
| weather | yes | 4 | 0.0007 | NA | NA | no drift |

### Shifted test split

| Input | Model feature | Bins | PSI | KS | KS p | Flag |
| --- | --- | --- | --- | --- | --- | --- |
| items | yes | 6 | 0.0007 | 0.0080 | 1 | no drift |
| order_value_inr | yes | 10 | 0.0017 | 0.0133 | 0.886 | no drift |
| distance_km | yes | 10 | 4.8945 | 0.6178 | 3.41e-321 | significant drift |
| prep_time_min | no | 10 | 0.0030 | 0.0144 | 0.832 | no drift |
| rider_load | yes | 5 | 0.0009 | 0.0048 | 1 | no drift |
| promo_used | yes | 1 | 0.0000 | 0.0080 | 1 | no drift |
| weather | yes | 4 | 0.2326 | NA | NA | significant drift |

The shifted copy adds 4 km to observed distances and has 598 heavy-rain rows, with seed 42.

Investigate significant drift and check recent labelled performance before retraining. Retrain on reviewed recent data if the shift persists and the model fails the release gates.

## Fairness

| City | Orders | Cancellations | Selection rate | TPR | FPR | Precision |
| --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 0.1873 | 0.5758 | 0.1608 | 0.1959 |
| Delhi | 450 | 25 | 0.1511 | 0.5600 | 0.1271 | 0.2059 |
| Hyderabad | 426 | 29 | 0.1761 | 0.6897 | 0.1385 | 0.2667 |
| Mumbai | 525 | 29 | 0.2171 | 0.6552 | 0.1915 | 0.1667 |
| Pune | 473 | 41 | 0.1670 | 0.5610 | 0.1296 | 0.2911 |

Demographic parity difference is 0.0660, equal opportunity difference is 0.1297, and the selection ratio is 0.6959. The ratio is flagged below 0.80.

City estimates have few cancellations and can vary substantially. Pilot a confirmation rule that excludes city and compare selection rates, recall and cost by city. Other features may still reflect city differences, and removing city may reduce predictive performance.

## Privacy

Direct identifiers are keys that identify an individual or record. Quasi-identifiers can narrow identity when combined. Non-identifying fields are classified in isolation, and linked records still require care.

| File | Column or key | Classification | Reason |
| --- | --- | --- | --- |
| orders.csv | order_id | direct identifier | Unique record or person key |
| orders.csv | customer_id | direct identifier | Unique record or person key |
| orders.csv | restaurant_id | quasi-identifier | Can identify or narrow a person or place when combined |
| orders.csv | order_ts | quasi-identifier | Can identify or narrow a person or place when combined |
| orders.csv | city | quasi-identifier | Can identify or narrow a person or place when combined |
| orders.csv | items | non-identifying | General attribute or policy label on its own |
| orders.csv | order_value_inr | non-identifying | General attribute or policy label on its own |
| orders.csv | distance_km | non-identifying | General attribute or policy label on its own |
| orders.csv | prep_time_min | non-identifying | General attribute or policy label on its own |
| orders.csv | rider_load | non-identifying | General attribute or policy label on its own |
| orders.csv | weather | non-identifying | General attribute or policy label on its own |
| orders.csv | payment_mode | non-identifying | General attribute or policy label on its own |
| orders.csv | promo_used | non-identifying | General attribute or policy label on its own |
| orders.csv | delivery_time_min | non-identifying | General attribute or policy label on its own |
| orders.csv | cancelled | non-identifying | General attribute or policy label on its own |
| orders.csv | refund_issued | non-identifying | General attribute or policy label on its own |
| restaurants.csv | restaurant_id | quasi-identifier | Can identify or narrow a person or place when combined |
| restaurants.csv | cuisine | non-identifying | General attribute or policy label on its own |
| restaurants.csv | rating | non-identifying | General attribute or policy label on its own |
| restaurants.csv | avg_prep_min | non-identifying | General attribute or policy label on its own |
| restaurants.csv | price_tier | non-identifying | General attribute or policy label on its own |
| customers.csv | customer_id | direct identifier | Unique record or person key |
| customers.csv | city | quasi-identifier | Can identify or narrow a person or place when combined |
| customers.csv | monthly_orders | non-identifying | General attribute or policy label on its own |
| customers.csv | avg_order_value_inr | non-identifying | General attribute or policy label on its own |
| customers.csv | promo_share | non-identifying | General attribute or policy label on its own |
| customers.csv | late_night_share | non-identifying | General attribute or policy label on its own |
| interactions.csv | user_id | direct identifier | Unique record or person key |
| interactions.csv | restaurant_id | quasi-identifier | Can identify or narrow a person or place when combined |
| interactions.csv | rating | non-identifying | General attribute or policy label on its own |
| tickets.csv | ticket_id | direct identifier | Unique record or person key |
| tickets.csv | text | quasi-identifier | Can identify or narrow a person or place when combined |
| tickets.csv | category | non-identifying | General attribute or policy label on its own |
| anomaly_truth.csv | order_id | direct identifier | Unique record or person key |
| help_center.json | doc_id | non-identifying | General attribute or policy label on its own |
| help_center.json | text | non-identifying | Synthetic policy or evaluation text |
| golden_set.json | expected_doc_id | non-identifying | General attribute or policy label on its own |
| golden_set.json | question | non-identifying | Synthetic policy or evaluation text |
| oos_questions.json | question | non-identifying | Synthetic policy or evaluation text |
| oos_questions.json | scope | non-identifying | General attribute or policy label on its own |

Pseudonymisation replaces identifiers with a token that can be linked back using separate information. Anonymisation removes the ability to reasonably identify a person from the data. Prediction logs omit identifiers entirely because the metrics do not require them.

## Human oversight

| Risk band | Action | Test orders | Orders per 1,000 | Cost proxy INR per 1,000 |
| --- | --- | --- | --- | --- |
| Below 0.10 | No action | 1959 | 818.9799 | 3110.3679 |
| 0.10 to below 0.50 | Proactive confirmation message | 414 | 173.0769 | 2081.9398 |
| 0.50 and above | Human support call | 19 | 7.9431 | 37.6254 |

The lower boundary is the training cost-selected threshold and 0.50 is the standard threshold included in the Part B sweep. Volumes use held-out predictions. The proxy charges INR 120 for a missed cancellation and INR 15 for a flagged completed order. Message and call costs were not separately measured, so estimate them before operational use.

## Model documentation

The model cards and decision records are in docs. The service loads the saved pipelines once and uses their stored feature construction and preprocessing.

## Reproduction

Run PYTHONPATH=. python scripts/partE_report.py from the repository root.
