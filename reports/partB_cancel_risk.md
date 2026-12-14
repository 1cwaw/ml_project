# Part B — Stage 2: Cancellation-Risk Classification

## Problem framing and imbalance

The positive class is `cancelled=1`. A false negative (a cancellation not flagged) costs INR 120 in wasted rider dispatch; a false positive (a completed order flagged) costs INR 15 in a proactive confirmation call. All five compared approaches use the same shuffled, stratified five-fold split of `data/train.csv` (seed 42).

| Split | Not cancelled (0) | Cancelled (1) | Positive rate |
| --- | --- | --- | --- |
| train | 8942 | 626 | 0.0654 |
| test | 2235 | 157 | 0.0656 |

A never-cancelled classifier has test accuracy **0.9344**. The no-skill precision–recall AUC is the test positive rate, **0.0656**. Accuracy is misleading because predicting the majority class can look strong while missing nearly every cancellation; ROC-AUC can also obscure performance on a rare positive class. Average precision (reported here as PR-AUC) focuses on precision/recall for the positive class and is the selection metric.

## Leakage audit

A reporting-only logistic regression using `refund_issued` and `delivery_time_min` achieved test ROC-AUC **0.9975**. This inflated score is not eligible for deployment: `delivery_time_min` is a future completed-order outcome, and `refund_issued` is recorded after resolution (and is directly tied to cancellations in this synthetic generator). Both are excluded from every leak-free model below. The ETA feature timing decisions are unchanged: actual `prep_time_min` is excluded; `rider_load` is retained under the after-rider-assignment scoring assumption.

## Logistic regression diagnostics at threshold 0.50

Class weights are inverse-frequency weights computed from the training labels: class 0 = 0.5350, class 1 = 7.6422.

| Model | Precision | Recall | F1 | Accuracy |
| --- | --- | --- | --- | --- |
| Default logistic regression | 0.6842 | 0.0828 | 0.1477 | 0.9373 |
| Class-weighted logistic regression | 0.1669 | 0.7389 | 0.2723 | 0.7408 |

Default logistic-regression confusion matrix (rows are actual, columns are predicted):

| Actual | Predicted 0 | Predicted 1 |
| --- | --- | --- |
| Actual 0 | 2229 | 6 |
| Actual 1 | 144 | 13 |

Class-weighted logistic-regression confusion matrix (rows are actual, columns are predicted):

| Actual | Predicted 0 | Predicted 1 |
| --- | --- | --- |
| Actual 0 | 1656 | 579 |
| Actual 1 | 41 | 116 |

The default model's precision, recall, and F1 were recomputed from TN/FP/FN/TP and asserted equal to the library metrics within 1e-12. Hard class predictions are not probabilities; the probability column below retains risk information that a 0/1 thresholded label hides.

| Order ID | Actual cancelled | Predicted probability | Predicted class at 0.50 |
| --- | --- | --- | --- |
| 100376 | 0 | 0.0193 | 0 |
| 105045 | 0 | 0.2063 | 0 |
| 105272 | 0 | 0.0111 | 0 |
| 104708 | 0 | 0.0075 | 0 |
| 101619 | 1 | 0.5299 | 1 |

## Five-approach cross-validation comparison

Scores are means across the same five stratified folds; the PR-AUC column is average precision. Precision, recall, and F1 use the estimator's default 0.50 class threshold. SMOTE is an `imblearn.pipeline.Pipeline` step after preprocessing, so oversampling occurs only inside each training fold and never on its validation fold or the test set.

| Approach | Mean precision | Mean recall | Mean F1 | Mean PR-AUC | PR-AUC fold SD | Mean ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic regression (default) | 0.4996 | 0.0479 | 0.0869 | 0.2635 | 0.0384 | 0.7799 |
| Random forest (class weights) | 0.2216 | 0.4729 | 0.3014 | 0.2546 | 0.0417 | 0.7749 |
| Logistic regression + SMOTE | 0.1558 | 0.6982 | 0.2547 | 0.2501 | 0.0335 | 0.7755 |
| Logistic regression (class weights) | 0.1531 | 0.6870 | 0.2503 | 0.2496 | 0.0336 | 0.7775 |
| XGBoost (scale_pos_weight) | 0.1875 | 0.5528 | 0.2798 | 0.2443 | 0.0266 | 0.7653 |

Selected by the highest mean cross-validated PR-AUC: **Logistic regression (default)**. The second-best mean was 0.2546; the difference from the best was 0.0088, versus a top-model fold SD of 0.0384. The top two are within one fold SD, so this is a near-tie; the stated mean-PR-AUC rule still selects the first.

## Decision tree interpretability and pruning

| Tree | Train PR-AUC | Test PR-AUC | Train–test gap |
| --- | --- | --- | --- |
| Unpruned | 1.0000 | 0.0804 | 0.9196 |
| Pruned (max_depth=4, min_samples_leaf=40) | 0.2145 | 0.2150 | -0.0005 |

The unpruned tree's root Gini impurity was recomputed as 1 − Σpᵢ² = 0.12229161; the library value was 0.12229161; absolute difference 1.11e-16 (assertion passed). Pruning used fixed max_depth=4 and min_samples_leaf=40 rather than test-set tuning. The train–test PR-AUC gap changed from 0.9196 to -0.0005.

Pruned tree rules (maximum depth 4):

```text
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- num__order_value_inr <= -0.10
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.10
|   |   |   |   |--- class: 1
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- num__order_value_inr <= -0.16
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.16
|   |   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- num__order_value_inr <= -0.16
|   |   |   |--- num__distance_km <= 2.22
|   |   |   |   |--- class: 0
|   |   |   |--- num__distance_km >  2.22
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.16
|   |   |   |--- num__hour <= -0.76
|   |   |   |   |--- class: 0
|   |   |   |--- num__hour >  -0.76
|   |   |   |   |--- class: 0
```

## Threshold selection by business cost

The selected approach's training out-of-fold probabilities were swept from 0.05 to 0.95 in 0.01 steps. Cost = (INR 120 × false negatives + INR 15 × false positives) / order count × 1,000. The minimum-cost threshold is **0.10**, with OOF cost INR **5640.68 per 1,000 orders** (FN=275, FP=1398); ties choose the lower threshold.

| Threshold | OOF cost (INR/1,000) | False negatives | False positives |
| --- | --- | --- | --- |
| 0.0500 | 6874.4774 | 146 | 3217 |
| 0.0600 | 6375.9406 | 175 | 2667 |
| 0.0700 | 6073.3696 | 205 | 2234 |
| 0.0800 | 5891.5134 | 232 | 1902 |
| 0.0900 | 5704.9540 | 252 | 1623 |
| 0.1000 | 5640.6773 | 275 | 1398 |
| 0.1100 | 5714.3604 | 303 | 1221 |
| 0.1200 | 5681.4381 | 321 | 1056 |
| 0.1300 | 5720.6313 | 339 | 937 |
| 0.1400 | 5736.3085 | 354 | 827 |
| 0.1500 | 5902.4875 | 378 | 741 |
| 0.1600 | 5926.0033 | 389 | 668 |
| 0.1700 | 5987.1446 | 402 | 603 |
| 0.1800 | 6007.5251 | 412 | 536 |
| 0.1900 | 6096.8855 | 427 | 473 |
| 0.2000 | 6195.6522 | 441 | 424 |
| 0.2100 | 6244.2517 | 451 | 375 |
| 0.2200 | 6306.9607 | 460 | 343 |
| 0.2300 | 6383.7793 | 471 | 304 |
| 0.2400 | 6441.7851 | 480 | 269 |
| 0.2500 | 6507.6296 | 488 | 247 |
| 0.2600 | 6513.9005 | 492 | 219 |
| 0.2700 | 6554.6614 | 498 | 197 |
| 0.2800 | 6592.2868 | 504 | 173 |
| 0.2900 | 6609.5318 | 507 | 160 |
| 0.3000 | 6705.1630 | 516 | 149 |
| 0.3100 | 6758.4657 | 522 | 135 |
| 0.3200 | 6808.6329 | 527 | 127 |
| 0.3300 | 6819.6070 | 529 | 118 |
| 0.3400 | 6888.5870 | 536 | 106 |
| 0.3500 | 6973.2441 | 544 | 96 |
| 0.3600 | 7003.0309 | 547 | 91 |
| 0.3700 | 7081.4172 | 554 | 85 |
| 0.3800 | 7150.3972 | 560 | 81 |
| 0.3900 | 7166.0744 | 562 | 75 |
| 0.4000 | 7230.3512 | 568 | 68 |
| 0.4100 | 7235.0543 | 569 | 63 |
| 0.4200 | 7239.7575 | 570 | 58 |
| 0.4300 | 7274.2475 | 573 | 56 |
| 0.4400 | 7277.3829 | 574 | 50 |
| 0.4500 | 7308.7375 | 577 | 46 |
| 0.4600 | 7357.3370 | 581 | 45 |
| 0.4700 | 7380.8528 | 583 | 44 |
| 0.4800 | 7438.8587 | 588 | 41 |
| 0.4900 | 7470.2132 | 591 | 37 |
| 0.5000 | 7528.2191 | 596 | 34 |
| 0.5100 | 7536.0577 | 597 | 31 |
| 0.5200 | 7572.1154 | 600 | 30 |
| 0.5300 | 7595.6313 | 602 | 29 |
| 0.5400 | 7606.6054 | 603 | 28 |
| 0.5500 | 7639.5276 | 606 | 25 |
| 0.5600 | 7636.3921 | 606 | 23 |
| 0.5700 | 7641.0953 | 607 | 18 |
| 0.5800 | 7674.0176 | 610 | 15 |
| 0.5900 | 7670.8821 | 610 | 13 |
| 0.6000 | 7667.7467 | 610 | 11 |
| 0.6100 | 7680.2885 | 611 | 11 |
| 0.6200 | 7725.7525 | 615 | 8 |
| 0.6300 | 7750.8361 | 617 | 8 |
| 0.6400 | 7763.3779 | 618 | 8 |
| 0.6500 | 7772.7843 | 619 | 6 |
| 0.6600 | 7785.3261 | 620 | 6 |
| 0.6700 | 7797.8679 | 621 | 6 |
| 0.6800 | 7797.8679 | 621 | 6 |
| 0.6900 | 7797.8679 | 621 | 6 |
| 0.7000 | 7796.3002 | 621 | 5 |
| 0.7100 | 7794.7324 | 621 | 4 |
| 0.7200 | 7807.2742 | 622 | 4 |
| 0.7300 | 7807.2742 | 622 | 4 |
| 0.7400 | 7807.2742 | 622 | 4 |
| 0.7500 | 7807.2742 | 622 | 4 |
| 0.7600 | 7804.1388 | 622 | 2 |
| 0.7700 | 7804.1388 | 622 | 2 |
| 0.7800 | 7802.5711 | 622 | 1 |
| 0.7900 | 7815.1129 | 623 | 1 |
| 0.8000 | 7815.1129 | 623 | 1 |
| 0.8100 | 7815.1129 | 623 | 1 |
| 0.8200 | 7815.1129 | 623 | 1 |
| 0.8300 | 7815.1129 | 623 | 1 |
| 0.8400 | 7815.1129 | 623 | 1 |
| 0.8500 | 7815.1129 | 623 | 1 |
| 0.8600 | 7813.5452 | 623 | 0 |
| 0.8700 | 7813.5452 | 623 | 0 |
| 0.8800 | 7826.0870 | 624 | 0 |
| 0.8900 | 7826.0870 | 624 | 0 |
| 0.9000 | 7838.6288 | 625 | 0 |
| 0.9100 | 7838.6288 | 625 | 0 |
| 0.9200 | 7851.1706 | 626 | 0 |
| 0.9300 | 7851.1706 | 626 | 0 |
| 0.9400 | 7851.1706 | 626 | 0 |
| 0.9500 | 7851.1706 | 626 | 0 |

On the untouched test split, the selected model's PR-AUC is **0.3374**. Test results at the standard 0.50 threshold and the fixed OOF cost threshold are:

| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Cost (INR/1,000) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.50 default threshold | 2229 | 6 | 144 | 13 | 0.6842 | 0.0828 | 0.1477 | 7261.7057 |
| Cost-selected threshold 0.10 | 1897 | 338 | 62 | 95 | 0.2194 | 0.6051 | 0.3220 | 5229.9331 |

Cost-selected threshold confusion matrix (rows are actual, columns are predicted):

| Actual | Predicted 0 | Predicted 1 |
| --- | --- | --- |
| Actual 0 | 1897 | 338 |
| Actual 1 | 62 | 95 |

The fixed threshold and the fitted classifier are saved for serving; the threshold was never selected from test outcomes.

## XGBoost explanation with SHAP

XGBoost is included in the comparison. SHAP is computed with a tree explainer even if another approach wins. Values are on the raw log-odds margin; base value plus all feature contributions reconstructs the model margin for the three shown test orders.

| Feature | Mean absolute SHAP value |
| --- | --- |
| num__rider_load | 0.5149 |
| num__order_value_inr | 0.4621 |
| num__distance_km | 0.4605 |
| cat__payment_mode_cod | 0.4219 |
| num__promo_used | 0.2548 |

| Risk position | Order ID | XGB risk probability | Base value | Top feature | SHAP contribution |
| --- | --- | --- | --- | --- | --- |
| highest predicted risk | 106784 | 0.9580 | 0.0751 | num__distance_km | 0.9941 |
| highest predicted risk | 106784 | 0.9580 | 0.0751 | cat__payment_mode_cod | 0.6547 |
| highest predicted risk | 106784 | 0.9580 | 0.0751 | num__rider_load | 0.4621 |
| near-median predicted risk | 104281 | 0.2346 | 0.0751 | num__distance_km | -0.5972 |
| near-median predicted risk | 104281 | 0.2346 | 0.0751 | num__order_value_inr | -0.3834 |
| near-median predicted risk | 104281 | 0.2346 | 0.0751 | num__rider_load | 0.3330 |
| lowest predicted risk | 104266 | 0.0054 | 0.0751 | num__rider_load | -1.2505 |
| lowest predicted risk | 104266 | 0.0054 | 0.0751 | num__avg_prep_min | -1.1723 |
| lowest predicted risk | 104266 | 0.0054 | 0.0751 | num__promo_used | -0.8021 |

For the selected highest-, near-median-, and lowest-risk explanations, maximum absolute additivity error was 2.22e-06; each is within 1e-4 of the XGBoost raw margin.

Order 106784 (highest predicted risk, XGBoost probability 0.958) is most influenced by num__distance_km (+0.994), cat__payment_mode_cod (+0.655), num__rider_load (+0.462); positive contributions raise log-odds and negative contributions lower them.
Order 104281 (near-median predicted risk, XGBoost probability 0.235) is most influenced by num__distance_km (-0.597), num__order_value_inr (-0.383), num__rider_load (+0.333); positive contributions raise log-odds and negative contributions lower them.
Order 104266 (lowest predicted risk, XGBoost probability 0.005) is most influenced by num__rider_load (-1.250), num__avg_prep_min (-1.172), num__promo_used (-0.802); positive contributions raise log-odds and negative contributions lower them.

## Saved artefacts

The selected leak-free pipeline (Logistic regression (default)) is saved at `models/cancel_pipeline.joblib` (0.00 MB; limit 25 MB). The cost-selected threshold is in `models/cancel_threshold.json`: `0.10`. The saved pipeline begins with the shared `build_features` transformer and contains the fitted preprocessing steps; model files must never be loaded from an untrusted source.
