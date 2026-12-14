# Part A — Data Foundation and Statistical Audit

## Reproduction and data boundary

Run from the repository root with `PYTHONPATH=.`: `python scripts/partA_clean_and_audit.py`. All cleaning, split-specific statistics, outlier fences, imputation values, exploratory statistics, and hypothesis tests below are fit on the training split only. The held-out test split is used only to save the shared Part B evaluation file and report its row/class counts and outlier flags.

Environment for this run: Python 3.11.9, NumPy 2.4.6, pandas 3.1.2, SciPy 1.17.1, scikit-learn 1.9.1; split seed 42.

The cleaned dataset has **11,960 rows**. The split files are `data/train.csv` (9,568 rows) and `data/test.csv` (2,392 rows); imputed copies are `data/train_imputed.csv` and `data/test_imputed.csv`.

## Cleaning and missing-cell audit

Missing cells count only `distance_km`, `prep_time_min`, `rider_load`, and `weather`. The raw CSV is deliberately loaded with `keep_default_na=False, na_values=['']` so literal `NA` remains text until cleaning step 2.

| Stage | Rows | Missing cells |
| --- | --- | --- |
| Raw input | 12400 | 1245 |
| Step 1 — remove exact duplicates | 12000 | 1200 |
| Step 2 — standardise strings | 12000 | 1440 |
| Step 3 — correct types | 12000 | 1440 |
| Step 4 — remove impossible values | 11960 | 1437 |
| Train — IQR outlier flags | 9568 | 1148 |
| Test — training IQR fences applied | 2392 | 289 |
| Train — median/mode imputed | 9568 | 0 |
| Test — training median/mode applied | 2392 | 0 |

Cleaning step 1 drops exact duplicate rows and keeps the first. Step 2 trims strings, title-cases cities, maps Bangalore to Bengaluru, and converts the literal weather value `NA` to missing. Step 3 parses year-first and day-first timestamps with their own explicit formats and converts order values such as `INR 1,240` to numeric. Step 4 removes only zero-item and negative-distance orders; valid extreme baskets remain for Part C.

Post-cleaning checks passed: no duplicate rows; exactly the five expected cities; item counts at least one; all observed distances positive; every timestamp parsed and inside 1 Jan–30 Apr 2026; and numeric order values.

## Split, outliers, and imputation

The split is 80/20 with `random_state=42`, stratified on `cancelled`. The training-only IQR fences are applied to both splits and flagged rows are kept. Numeric medians and the weather mode are learned from training only and applied to both imputed copies.

| Split | Orders | Cancelled | Cancellation rate |
| --- | --- | --- | --- |
| train | 9568 | 626 | 0.0654 |
| test | 2392 | 157 | 0.0656 |

Training IQR fences for `order_value_inr`: Q1=404.00, Q3=1066.00, IQR=662.00, lower=-589.00, upper=2059.00.

| Split | Rows | Rows flagged (kept) |
| --- | --- | --- |
| Training | 9568 | 124 |
| Test | 2392 | 30 |

| Imputed column | Training value applied to both splits |
| --- | --- |
| distance_km | 3.5600 |
| prep_time_min | 18.2000 |
| rider_load | 2.0000 |
| weather | clear |

The imputed training and test outputs contain zero missing values. The non-imputed `train.csv` and `test.csv` retain their missing values so Part B can fit imputers inside its model pipelines and cross-validation.

## Reference joins and business summaries

The imputed training data was left-joined to restaurants and customers with separate `_merge_restaurant` and `_merge_customer` indicators. Unmatched restaurant rows: 0; unmatched customer rows: 0.

### Mean ETA, order count, and cancellation rate by city and weather

| City | Weather | Mean delivery time (min) | Orders | Cancellation rate |
| --- | --- | --- | --- | --- |
| Bengaluru | clear | 51.6830 | 1332 | 0.0593 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Delhi | clear | 51.3877 | 1304 | 0.0521 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Hyderabad | clear | 51.4180 | 1249 | 0.0568 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630 |
| Mumbai | clear | 51.4955 | 1502 | 0.0732 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Pune | clear | 51.6214 | 1372 | 0.0510 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |
| Pune | rain | 57.2152 | 428 | 0.0561 |

### Orders above 60 minutes by city

| City | Orders | Orders >60 min | Percent >60 min |
| --- | --- | --- | --- |
| Bengaluru | 1892 | 573 | 30.2854 |
| Delhi | 1862 | 572 | 30.7197 |
| Hyderabad | 1733 | 506 | 29.1979 |
| Mumbai | 2119 | 638 | 30.1085 |
| Pune | 1962 | 589 | 30.0204 |

### Independent NumPy calculation

NumPy boolean masks and axis operations reproduce the pandas city percentages and 5×3 city/weather mean matrix (no row-wise Python loops). Maximum absolute difference across both summaries: **0.000000000000**.

| City | clear | rain | heavy_rain |
| --- | --- | --- | --- |
| Bengaluru | 51.6830 | 57.9879 | 65.6164 |
| Mumbai | 51.4955 | 58.1499 | 64.6113 |
| Delhi | 51.3877 | 57.2132 | 64.7141 |
| Hyderabad | 51.4180 | 56.6504 | 65.8387 |
| Pune | 51.6214 | 57.2152 | 67.6938 |

| City | Percent of orders >60 min |
| --- | --- |
| Bengaluru | 30.2854 |
| Mumbai | 30.1085 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Pune | 30.0204 |

## Training-set exploratory analysis

| Feature | Skew before transform | Skew after log1p |
| --- | --- | --- |
| delivery_time_min | 0.7173 | -0.0730 |
| order_value_inr | 10.5778 | 0.6741 |

Three numeric order-time inputs with the largest absolute Pearson correlation with `delivery_time_min`:

| Feature | Correlation with delivery_time_min |
| --- | --- |
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| rider_load | 0.1915 |

### Data-quality dimensions

| Dimension | Observed defect | Affected raw rows | Cleaning action |
| --- | --- | --- | --- |
| Accuracy | 25 zero-item rows and 15 negative-distance rows | 40 | Step 4 removes these impossible rows; no extreme valid baskets are removed. |
| Completeness | Blank numeric inputs and weather encoded as literal NA | 1432 | Step 2 converts weather NA to missing; training-only imputation follows the split. |
| Consistency | 2484 day-first timestamps, 1028 noncanonical city rows, 1254 INR-formatted values | 4250 | Steps 2 and 3 standardise cities, timestamps, and basket-value types. |
| Timeliness | Out-of-window timestamps: 0; after 14 Dec 2026: 0 | 0 | No timestamps outside the specified Jan–Apr window were found after parsing. |

## Statistical tests on imputed training data

All tests use α=0.05. For Shapiro–Wilk, H0 is that the sampled group is normally distributed and H1 is that it is not.

| Weather group | Sample size | Shapiro statistic | p-value | Decision |
| --- | --- | --- | --- | --- |
| clear | 500 | 0.9658 | < 0.0001 | Reject normality |
| rain | 500 | 0.9823 | < 0.0001 | Reject normality |

Clear mean delivery time: 51.50 min; rain mean: 58.28 min. Because at least one sample rejected the normality check, the group comparison used **Mann–Whitney U test**.

H0/H1, test results, α, and decisions:

| Question | H0 / H1 | Test | Statistic | p-value | α | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| Clear vs rain delivery time | H0: the two groups have the same distribution; H1: they differ. | Mann–Whitney U test | 89128.5000 | < 0.0001 | 0.0500 | Reject H0: the sampled delivery-time distributions differ by weather. |
| Delivery time across cities | H0: all five city distributions are equal; H1: at least one differs. | Kruskal–Wallis test | 2.9936 | 0.5589 | 0.0500 | Do not reject H0: no city-level difference was detected by this test. |
| Payment mode vs cancellation | H0: payment mode and cancellation are independent; H1: they are associated. | Chi-square test of independence | 182.2249 | < 0.0001 | 0.0500 | Reject H0: payment mode and cancellation are associated in this sample; association does not establish causation. |
| Mean delivery-time interval | N/A: interval estimate, not a null-hypothesis test. | Normal-approximation 95% CI | 53.9166 | N/A | 0.0500 | Mean 53.92 min; 95% CI [53.62, 54.21] min. A 95% confidence interval procedure built this way would cover the population mean in about 95% of repeated samples. |

For the five-city comparison, normality was also checked on reproducible samples of up to 500 delivery times per city; the selected test follows those checks:

| City | Sample size | Shapiro statistic | p-value | Decision |
| --- | --- | --- | --- | --- |
| Bengaluru | 500 | 0.9673 | < 0.0001 | Reject normality |
| Mumbai | 500 | 0.9756 | < 0.0001 | Reject normality |
| Delhi | 500 | 0.9724 | < 0.0001 | Reject normality |
| Hyderabad | 500 | 0.9827 | < 0.0001 | Reject normality |
| Pune | 500 | 0.9601 | < 0.0001 | Reject normality |

The chi-square result, even if significant, is an association and does not prove payment mode causes cancellation because other order and customer factors may explain the pattern.

Observed payment-mode counts:

| Payment mode | 0 | 1 |
| --- | --- | --- |
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected counts if payment mode and cancellation were independent:

| Payment mode | 0 | 1 |
| --- | --- | --- |
| card | 1810.2690 | 126.7310 |
| cod | 1701.8585 | 119.1415 |
| upi | 4577.5414 | 320.4586 |
| wallet | 852.3311 | 59.6689 |

Chi-square degrees of freedom: 3.

The training-set mean delivery time is **53.92 minutes**, with a 95% normal-approximation interval of **[53.62, 54.21] minutes**, calculated as x̄ ± 1.96·s/√n using the sample standard deviation. The procedure's 95% interpretation is about coverage over repeated samples, not a 95% probability that this already-computed interval contains the fixed population mean.

For the clear-versus-rain test, a Type I error would conclude the group distributions differ when they do not; a Type II error would miss a real difference. The selected test statistic was 89128.5000 with p-value < 0.0001.

## Reproduction outputs

The script writes `data/train.csv`, `data/test.csv`, `data/train_imputed.csv`, and `data/test_imputed.csv`, then regenerates this report. All random sampling and splitting use seed 42.
