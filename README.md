# Order Intelligence Platform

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
| `data/oos_questions.json` | Eight near- and far-domain questions used to tune the refusal threshold. |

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

Parts A–E have implementations and reports. The API, model checks, monitoring, drift analysis, and responsible AI documents are included. See the verification log for the scope of the local run and remaining submission items. To rerun Part A from the repository root in PowerShell:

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

## Part D — Support Assistant

The final support assistant uses `sentence-transformers/all-MiniLM-L6-v2` to generate normalised 384-dimensional semantic embeddings. ChromaDB 1.5.9 stores the cosine-similarity index locally. Retrieval combines semantic search, BM25 keyword search, reciprocal rank fusion (k=60), and cross-encoder reranking using `cross-encoder/ms-marco-MiniLM-L-6-v2`.

Ticket triage, grounded answer generation and automated judging use deterministic local stubs. Both pretrained retrieval models run on CPU and require only an initial internet download. No paid service or API key is required.

### Reproduction

```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe scripts/partD_build_index.py
.\.venv\Scripts\python.exe scripts/partD_support_assistant.py
```

### Final results

| Metric | Result |
|---|---:|
| Indexed policy documents | 18 |
| Embedding dimensions | 384 |
| Zero-shot triage accuracy | 100% |
| Few-shot triage accuracy | 100% |
| Hit Rate@3 | 87.50% |
| Mean Reciprocal Rank | 0.8620 |
| Similarity threshold | 0.30 |
| Correct golden answers | 13/16 |
| Incorrect golden answers | 3/16 |
| Refused golden questions | 0/16 |
| Exact answer accuracy | 81.25% |
| Out-of-scope refusal rate | 62.50% |
| Combined correct-behaviour rate | 87.50% |
| Human–judge mean absolute difference | 0.1250 |
| Human–judge agreement within one point | 100% |

The semantic retrieval upgrade improved exact answer accuracy from 43.75% to 81.25%. However, incorrect policy retrieval and insufficient rejection of out-of-scope questions remain limitations. Human oversight is necessary before real-world deployment.

Independent student ratings are stored in `data/human_accuracy_ratings.json`. The evaluation script reproduces the results and regenerates the Part D report, judge outputs and support assistant configuration.

## Part E and service

The service uses the saved pipelines and threshold. Model quality checks, local prediction metrics, drift comparisons, model cards, decision records, and the oversight policy are included. Prediction logs omit request bodies and identifiers. ETA confidence is null because the point model has no calibrated uncertainty estimate. Cancellation confidence is the larger class probability. The latency distribution retains the latest 10,000 observations.

Docker was unavailable in the local environment. The Dockerfile is included and the service was verified locally. The original run did not include injection testing. An API injection assertion and Docker verification runner have now been added; see the follow-up evidence in docs/partE_followup.md. See `docs/verification_log.md` for the executed checks, timings, and gate results.

Run the API from the repository root in PowerShell

```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The health response is {"status":"ok"}. The service automatically builds the policy index when it is absent.

To verify Docker with Docker Desktop running:

```powershell
.venv/Scripts/python.exe scripts/partE_docker_verify.py
```

The runner records actual build, health, injection and prediction evidence in `docs/docker_verification.md`.

## Reproduction order

Use Python 3.11 from the repository root. The CPU package index supplies the pinned PyTorch build.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe data/generate_data.py
.\.venv\Scripts\python.exe scripts/partA_clean_and_audit.py
.\.venv\Scripts\python.exe scripts/partB_eta.py
.\.venv\Scripts\python.exe scripts/partB_cancel.py
.\.venv\Scripts\python.exe scripts/partB_neural.py
.\.venv\Scripts\python.exe scripts/partC_customer_intelligence.py
.\.venv\Scripts\python.exe scripts/partD_build_index.py
.\.venv\Scripts\python.exe scripts/partD_support_assistant.py
.\.venv\Scripts\python.exe scripts/partE_report.py
.\.venv\Scripts\python.exe scripts/partE_verify.py
```

The generator prints source counts. Part A prints cleaning and split counts. Part B prints selected model metrics and the cancellation threshold. Part C prints segment, anomaly and recommendation metrics. Part D prints index, retrieval and threshold results. Part E prints fairness and drift metrics followed by the API and gate exit statuses.

The main folders hold data, shared Python modules, saved models, reports, prompts, and verification documentation. The local Chroma store and prediction logs are recreated at runtime.


## Final support assistant configuration

The final implementation uses:

- Sentence Transformer: sentence-transformers/all-MiniLM-L6-v2.
- Normalised 384-dimensional semantic embeddings.
- Local ChromaDB cosine similarity.
- BM25 keyword retrieval.
- Reciprocal rank fusion with k=60.
- Cross-encoder: cross-encoder/ms-marco-MiniLM-L-6-v2.
- Deterministic ticket triage, policy answer and judge stubs.
- Selected similarity threshold: 0.30.

Both pretrained retrieval models run locally on CPU.
An initial internet download is required, but no API key
or paid service is needed.

### Retrieval upgrade results

| Metric | Original TF-IDF | Final semantic retrieval |
| --- | --- | --- |
| Hit Rate at 3 | 0.7500 | 0.8750 |
| Mean Reciprocal Rank | 0.6224 | 0.8620 |
| Correct answers | 7/16 | 13/16 |
| Incorrect answers | 2/16 | 3/16 |
| Refused golden questions | 7/16 | 0/16 |
| Exact answer accuracy | 43.75% | 81.25% |
| Combined correct behaviour | 0.5833 | 0.8750 |
| Out-of-scope refusals | 5/8 | 5/8 |

The final system still has retrieval errors and must not
be treated as a production-ready customer support service.

Independent student ratings are stored in
data/human_accuracy_ratings.json and are loaded by the
Part D evaluation script.

Docker is not installed on the development machine.
The assignment-approved local Uvicorn verification
alternative was used.

The original Git history has been preserved. The
eight-distinct-calendar-days requirement was not met.
