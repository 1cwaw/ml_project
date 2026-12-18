# Cancellation risk model card

## Intended use

Prioritize supportive order confirmation using the saved probability threshold. A person should review consequential decisions.

## Training data

Default logistic regression was fitted on 9,568 cleaned synthetic training orders. The threshold of 0.10 was chosen using training out-of-fold business costs. The held-out test set contains 2,392 orders.

## Metrics

Test average precision is 0.3374, precision is 0.2194, recall is 0.6051, and F1 is 0.3220. The following city metrics use the saved threshold.

| City | Orders | Cancellations | Selection rate | TPR | FPR | Precision |
| --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 0.1873 | 0.5758 | 0.1608 | 0.1959 |
| Delhi | 450 | 25 | 0.1511 | 0.5600 | 0.1271 | 0.2059 |
| Hyderabad | 426 | 29 | 0.1761 | 0.6897 | 0.1385 | 0.2667 |
| Mumbai | 525 | 29 | 0.2171 | 0.6552 | 0.1915 | 0.1667 |
| Pune | 473 | 41 | 0.1670 | 0.5610 | 0.1296 | 0.2911 |

## Limitations and ethical considerations

The positive class is rare and city estimates have limited support. Probabilities may change with the order mix. Avoid punitive action based on a score and review differences in customer contact rates.
