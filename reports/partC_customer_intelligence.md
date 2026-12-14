# Part C — Customer Intelligence

## Customer segmentation

The four behavioral inputs (`monthly_orders`, `avg_order_value_inr`, `promo_share`, and `late_night_share`) were standardized before fitting K-Means. Every model used 10 initializations and random_state=42. Dunn index is minimum distance between any two clusters divided by the largest within-cluster pairwise distance, computed from Euclidean distances in the standardized feature space.

| K | Within-cluster sum of squares | Dunn index |
| --- | --- | --- |
| 2 | 3587.0425 | 0.1740 |
| 3 | 900.6426 | 0.3342 |
| 4 | 811.7905 | 0.0108 |
| 5 | 741.7513 | 0.0138 |
| 6 | 702.1487 | 0.0282 |
| 7 | 667.2131 | 0.0282 |

**Chosen K=3.** WCSS drops by 2686.40 from K=2 to 3, then by 88.85 from K=3 to 4 (3.3% of the earlier drop), suggesting diminishing returns after K=3. The Dunn index is 0.3342 at K=3 versus 0.1740 at K=2 and 0.0108 at K=4; K=3 is a compact, interpretable compromise across both measures.

### Segment profiles and actions

| Cluster | Business segment | Customers | Mean monthly orders | Mean order value (INR) | Mean promo share | Mean late-night share | Action |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Late-night premium diners | 338 | 5.0760 | 647.2679 | 0.1501 | 0.4016 | Protect late-night restaurant and rider capacity; test premium late-night bundles. |
| 1 | Occasional value seekers | 842 | 3.0630 | 280.6185 | 0.1008 | 0.0545 | Use low-cost reactivation and value bundles instead of broad recurring discounts. |
| 2 | Promotion-led frequent diners | 620 | 9.0079 | 421.3138 | 0.4508 | 0.0974 | Use targeted, spend-threshold promotions to retain frequency while controlling discount cost. |

### PCA on standardized behavior features

| Component | Explained-variance ratio | Cumulative ratio |
| --- | --- | --- |
| 1 | 0.5341 | 0.5341 |
| 2 | 0.4046 | 0.9387 |
| 3 | 0.0337 | 0.9724 |
| 4 | 0.0276 | 1.0000 |

Components needed for at least 95% variance: **3**.

| Cluster | Business segment | PC1 centroid | PC2 centroid |
| --- | --- | --- | --- |
| 0 | Late-night premium diners | 1.4340 | 2.2305 |
| 1 | Occasional value seekers | -1.5106 | 0.0398 |
| 2 | Promotion-led frequent diners | 1.2697 | -1.2700 |

Two-dimensional PCA is a linear projection, so nonlinear structure and some within-segment variation can be hidden even when cluster separation looks clear. The analysis also uses only four synthetic behavior measures and omits customer context such as city, recency, and explicit preferences.

## Anomaly detection

Detection used the 11,960 cleaned Part A orders (train and test combined). Missing values in `items`, `order_value_inr`, `distance_km`, `prep_time_min`, and `rider_load` were filled with the corresponding median of this combined cleaned set. `anomaly_truth.csv` supplied the planted positive labels; it was used only for scoring.

| Method | Flagged rows | True positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Order-value z-score (\|z\| > 3) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| Order-value IQR fence | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| Isolation Forest (0.010) | 120 | 119 | 0.9917 | 0.9917 | 0.9917 |

### Isolation Forest contamination sensitivity

| Contamination | Flagged rows | True positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.010 | 120 | 119 | 0.9917 | 0.9917 | 0.9917 |
| 0.020 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

Deploy Order-value z-score (|z| > 3): it had the highest F1 (1.000) in this comparison, with precision 1.000 and recall 1.000. The z-score rule flagged 120 rows (1.00%) and found 120 planted anomalies. Z-scores can fail under strong skew or when many extremes inflate the mean and standard deviation; Part A's training skew was 10.58, so strong right skew is present. Only about one percent of rows were injected anomalies, so widespread masking by many extremes is limited, though the large baskets still affect the reference mean and spread.

## Item-based restaurant recommendation

The separate rating panel contains 19,694 ratings across a 3,000-user × 80-restaurant matrix; sparsity is **0.9179** (91.8%). A random 80/20 rating split with seed 42 was used. User means and centered ratings, item-item cosine similarities, and the item-based test predictions were fitted from the training ratings only.

Prediction rule: start with the training mean for user u; among restaurants u rated, keep up to 10 with positive cosine similarity to target restaurant i, ordered by descending similarity and then smaller restaurant ID. Add the weighted sum of the user's centered neighbor ratings divided by the sum of absolute similarities. If no positive neighbor exists, use the user's training mean; if the user has no training ratings, use the global training mean. Unrated matrix entries are zero after centering.

| Predictor | Test RMSE |
| --- | --- |
| Global training-mean predictor | 1.1751 |
| Item-based cosine predictor | 1.0055 |

The item-based RMSE is lower than the global-mean RMSE. At 91.8% sparsity, most user–restaurant pairs are unseen; sharing signal across similar restaurants helps fill gaps that a single global mean cannot distinguish.

### Top five recommendations (fit on all ratings; already-rated restaurants excluded)

| User ID | Rank | Restaurant ID | Cuisine | Predicted rating |
| --- | --- | --- | --- | --- |
| 1 | 1 | 71 | Chinese | 2.4691 |
| 1 | 2 | 58 | Chinese | 2.3439 |
| 1 | 3 | 56 | Biryani | 2.2886 |
| 1 | 4 | 46 | Biryani | 2.2824 |
| 1 | 5 | 6 | Chinese | 2.2787 |
| 2 | 1 | 42 | Biryani | 4.7815 |
| 2 | 2 | 68 | Biryani | 4.7236 |
| 2 | 3 | 10 | Chinese | 4.6988 |
| 2 | 4 | 8 | Chinese | 4.6801 |
| 2 | 5 | 59 | Biryani | 4.6446 |
| 3 | 1 | 1 | Desserts | 4.0000 |
| 3 | 2 | 11 | Pizza | 4.0000 |
| 3 | 3 | 12 | Pizza | 4.0000 |
| 3 | 4 | 13 | Pizza | 4.0000 |
| 3 | 5 | 14 | Desserts | 4.0000 |

Recommendations are ordered by predicted rating rounded to six decimals, descending; ties use the smaller restaurant ID.

## Reproduction

From the repository root, run `PYTHONPATH=. python scripts/partC_customer_intelligence.py`. The script regenerates this report from the committed synthetic source files and Part A split files.
