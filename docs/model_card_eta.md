# ETA model card

## Intended use

Estimate delivery time for synthetic orders after rider assignment. Use the estimate to inform planning and customer communication.

## Training data

The Lasso pipeline was fitted on 9,568 cleaned synthetic training orders. The held-out test set contains 2,392 orders. Training frequency counts are stored in the feature builder.

## Metrics

Test RMSE is 5.5830 minutes and MAE is 4.1518 minutes.

| City | Orders | RMSE | MAE |
| --- | --- | --- | --- |
| Bengaluru | 518 | 5.2842 | 4.0940 |
| Delhi | 450 | 5.4820 | 4.0353 |
| Hyderabad | 426 | 5.4392 | 3.8800 |
| Mumbai | 525 | 5.4286 | 4.0930 |
| Pune | 473 | 6.2533 | 4.6357 |

| Distance band | Orders | RMSE |
| --- | --- | --- |
| long | 330 | 6.3146 |
| medium | 1021 | 4.9655 |
| missing | 91 | 14.1592 |
| short | 950 | 4.3507 |

## Limitations and ethical considerations

The data is synthetic. Missing distance and long trips have larger errors in the Part B analysis. Monitor errors by city and distance before using estimates in practice. The estimate should not be treated as a guarantee.
