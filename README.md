# Zomato Order Intelligence Platform

## Project Overview

This repository contains the capstone implementation of a synthetic food-delivery order intelligence platform. The project integrates data preprocessing, statistical analysis, machine learning, deep learning, customer intelligence, retrieval-augmented support, AI guardrails, API deployment, and MLOps into a single reproducible system.

The project is divided into five parts:

| Part | Component | Marks |
|---|---|---:|
| A | Data Foundation and Statistical Analysis | 10 |
| B | Predictive Modelling and Deep Learning | 42 |
| C | Customer Intelligence | 12 |
| D | AI Support Assistant and Guardrails | 20 |
| E | Model Serving, MLOps and Responsible AI | 16 |
| **Total** | | **100** |

All datasets and policy documents are synthetic. No real Zomato customer data, proprietary policies, or production systems are used.

## Key Results

| Component | Selected Method | Result |
|---|---|---|
| Data cleaning | Deterministic preprocessing | 11,960 cleaned orders |
| ETA prediction | Lasso Regression | RMSE: 5.58 minutes |
| ETA baseline improvement | Lasso vs. training mean | 62.15% RMSE reduction |
| Cancellation prediction | Logistic Regression | PR-AUC: 0.3374 |
| Cancellation threshold | Business-cost optimisation | 0.10 |
| Neural network challenger | PyTorch MLP | 4,289 trainable parameters |
| Customer segmentation | K-Means | 3 customer clusters |
| Anomaly detection | Z-score | F1-score: 1.0000 |
| Recommendation system | Item-based Collaborative Filtering | RMSE: 1.0055 |
| Support assistant retrieval | Hybrid + Cross-encoder | Hit Rate@3: 87.50% |
| Support assistant accuracy | Grounded policy retrieval | 81.25% |
| Human–judge evaluation | Independent student ratings | MAE: 0.1250 |
| API prediction consistency | Offline vs. API comparison | Zero difference |
| MLOps release gates | Data, model and output validation | Passed |

The reported results were obtained from the synthetic datasets and local experimental runs. They should not be interpreted as evidence of equivalent performance on real-world food-delivery data.

## Repository Structure

| Directory or File | Purpose |
|---|---|
| `data/` | Synthetic data generator, datasets, cleaned splits and human evaluation ratings |
| `src/` | Reusable preprocessing and feature-engineering modules |
| `scripts/` | Reproduction and evaluation scripts for Parts A–E |
| `experiments/` | Model experiment tracking and comparison results |
| `models/` | Saved model pipelines, neural network weights and configurations |
| `reports/` | Detailed analysis and evaluation reports |
| `prompts/` | Ticket classification, RAG and evaluation prompts |
| `app/` | FastAPI service, policy retrieval and support assistant |
| `guardrails/` | Input security, harmful-content handling and output filtering |
| `mlops/` | Model release gates, monitoring and drift detection |
| `tests/` | API validation and prediction consistency tests |
| `docs/` | Verification evidence, model cards and decision records |
| `requirements.txt` | Pinned Python dependencies |
| `Dockerfile` | Container configuration |
| `.dockerignore` | Docker build exclusions |
| `.gitignore` | Version control exclusions |
| `PROJECT_PROGRESS.md` | Project development history and implementation decisions |

The local virtual environment, ChromaDB index, Python cache files and runtime prediction logs are excluded from version control and recreated locally.

## Environment and Installation

The project was developed and tested on Windows using Python 3.11.9.

The main technologies used are:

| Technology | Version |
|---|---|
| Python | 3.11.9 |
| NumPy | 2.4.6 |
| pandas | 3.1.2 |
| SciPy | 1.17.1 |
| scikit-learn | 1.9.1 |
| XGBoost | 3.0.5 |
| imbalanced-learn | 0.14.2 |
| SHAP | 0.49.1 |
| PyTorch | 2.14.1 CPU |
| ChromaDB | 1.5.9 |
| Sentence Transformers | 6.3.0 |
| Transformers | 5.27.1 |

The complete dependency list is available in `requirements.txt`.

### Clone the Repository

```powershell
git clone https://github.com/1cwaw/ml_project.git
cd ml_project
```

### Create the Python Environment

Run the following commands in PowerShell from the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
python -m pip check
$env:PYTHONPATH = "."
```

If PowerShell prevents virtual environment activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

The project runs locally on CPU. No paid API, external vector database service, or API key is required.

An internet connection is required for the initial installation of dependencies and downloading the pretrained retrieval models.

## Data Generation

All source data is generated deterministically using `data/generate_data.py` with random seed 2026.

To regenerate the original datasets:

```powershell
python data/generate_data.py
```

The generator produces:

- 12,400 raw order records.
- 12,000 unique order IDs.
- 400 exact duplicate order records.
- 19,694 user–restaurant interactions.
- 600 customer support tickets.
- 18 synthetic policy documents.
- 16 golden support questions.
- 8 out-of-scope support questions.

### Generated Data Files

| File | Contents |
|---|---|
| `data/orders.csv` | Deliberately dirty order records, delivery targets, cancellation labels and refund information |
| `data/restaurants.csv` | Restaurant IDs, cuisines, ratings, preparation times and price tiers |
| `data/customers.csv` | Customer IDs, cities, order frequency, spending and behavioural information |
| `data/interactions.csv` | User–restaurant ratings for collaborative filtering |
| `data/tickets.csv` | Customer support tickets and their categories |
| `data/anomaly_truth.csv` | Ground-truth IDs of deliberately injected anomalous orders |
| `data/help_center.json` | 18 synthetic policy documents |
| `data/golden_set.json` | 16 support questions with expected policy document IDs |
| `data/oos_questions.json` | Eight near-domain and far-domain questions |

The recommendation dataset uses a separate user panel. Its `user_id` values are not equivalent to the customer IDs in `customers.csv`.

The anomaly ground-truth labels are used only for evaluating the anomaly detection methods.

### Orders Data Dictionary

| Column | Description |
|---|---|
| `order_id` | Unique order identifier |
| `customer_id` | Customer key joining to `customers.csv` |
| `restaurant_id` | Restaurant key joining to `restaurants.csv` |
| `order_ts` | Order timestamp, stored in two text formats |
| `city` | Customer city with deliberate spelling, case and whitespace inconsistencies |
| `items` | Number of items in the order |
| `order_value_inr` | Basket value in Indian rupees |
| `distance_km` | Restaurant-to-customer distance |
| `prep_time_min` | Kitchen preparation time in minutes |
| `rider_load` | Number of orders already assigned to the rider |
| `weather` | Weather category, including deliberately missing values |
| `payment_mode` | Payment method |
| `promo_used` | Whether a promotion was used (0 or 1) |
| `delivery_time_min` | ETA regression target |
| `cancelled` | Cancellation classification target (0 or 1) |
| `refund_issued` | Post-outcome field that can introduce data leakage |

## Part A — Data Foundation and Statistical Analysis

Part A prepares the raw synthetic datasets for downstream machine learning and statistical analysis.

The implementation includes:

- Duplicate identification and removal.
- Data type conversion.
- Missing-value handling.
- City name standardisation.
- Invalid record handling.
- Outlier identification.
- Reference dataset joins.
- Exploratory data analysis.
- Statistical hypothesis testing.
- Training and testing data separation.
- Training-only imputation.
- Data quality assertions.

### Final Data Split

| Dataset | Number of Records |
|---|---:|
| Original raw orders | 12,400 |
| Cleaned orders | 11,960 |
| Training orders | 9,568 |
| Testing orders | 2,392 |

### Reproduction

```powershell
python scripts/partA_clean_and_audit.py
```

The script prints the cleaned row count, split sizes, outlier counts, missing-value checks and NumPy/pandas agreement.

Detailed report:

[Part A — Data Audit](reports/partA_data_audit.md)

## Part B — Predictive Modelling and Deep Learning

### Stage 1 — Delivery ETA Prediction

Multiple regression models are evaluated to predict delivery time using features available at the intended prediction stage.

The final selected model is Lasso Regression, chosen using validation performance.

| Metric | Result |
|---|---:|
| Baseline test RMSE | 14.7496 minutes |
| Lasso test RMSE | 5.5830 minutes |
| RMSE reduction | 62.15% |
| Test MAE | Approximately 4.15 minutes |
| Test R² | Approximately 0.8567 |

The selected model exceeds the required 30% improvement over the baseline.

The preprocessing and prediction pipeline is saved for reuse by the API.

### Reproduction

```powershell
python scripts/partB_eta.py
```

Detailed results:

- [ETA Model Report](reports/partB_eta_model.md)
- [Experiment Log](experiments/experiment_log.csv)

### Stage 2 — Cancellation Risk Prediction

Multiple classification approaches are evaluated for predicting whether an order will be cancelled.

Logistic Regression is selected using mean five-fold cross-validation PR-AUC.

A business-cost-based decision threshold is used instead of the default classification threshold of 0.50.

| Metric | Result |
|---|---:|
| Selected classifier | Logistic Regression |
| Test PR-AUC | 0.3374 |
| Selected threshold | 0.10 |
| Recall | 60.51% |
| Precision | 21.94% |
| Cost per 1,000 orders | INR 5,229.93 |

The implementation includes class-imbalance evaluation, threshold optimisation, model interpretation and SHAP analysis.

The selected threshold is stored in `models/cancel_threshold.json`.

### Reproduction

```powershell
python scripts/partB_cancel.py
```

Detailed report:

[Cancellation Risk Report](reports/partB_cancel_risk.md)

### Stage 3 — Neural Network Challenger

A PyTorch multilayer perceptron is implemented as a challenger to the selected cancellation classifier.

The neural network contains 4,289 trainable parameters and reuses the Stage 2 preprocessing and decision threshold for comparison.

| Metric | Logistic Regression | Neural Network |
|---|---:|---:|
| Test PR-AUC | 0.3374 | 0.2974 |
| Recall | 60.51% | 98.09% |
| Precision | 21.94% | 7.50% |
| Cost per 1,000 orders | INR 5,229.93 | INR 12,058.95 |

Although the neural network achieves higher recall, Logistic Regression is retained because it provides better PR-AUC and substantially lower business cost.

### Reproduction

```powershell
python scripts/partB_neural.py
```

Detailed report:

[Neural Network Challenger Report](reports/partB_neural_challenger.md)

## Part C — Customer Intelligence

Part C implements three customer intelligence techniques.

### Customer Segmentation

K-Means clustering is used to identify customer groups based on behavioural and spending characteristics.

The selected solution contains three customer clusters.

### Anomaly Detection

Statistical anomaly detection methods are evaluated against deliberately injected anomalous baskets.

The selected Z-score method achieves an F1-score of 1.0000 on the supplied synthetic anomaly labels.

This result is specific to the generated anomalies and should not be interpreted as perfect real-world anomaly detection performance.

### Restaurant Recommendation

Item-based collaborative filtering is used to predict user preferences and recommend restaurants.

| Method | RMSE |
|---|---:|
| Global mean baseline | 1.1751 |
| Item-based collaborative filtering | 1.0055 |

### Reproduction

```powershell
python scripts/partC_customer_intelligence.py
```

Detailed report:

[Customer Intelligence Report](reports/partC_customer_intelligence.md)

## Part D — AI Support Assistant

The support assistant provides policy-grounded responses to customer questions using a local retrieval-augmented architecture.

### Architecture

The assistant uses:

- `sentence-transformers/all-MiniLM-L6-v2` for semantic embeddings.
- Normalised 384-dimensional embedding vectors.
- ChromaDB for local cosine-similarity retrieval.
- BM25 for keyword-based retrieval.
- Reciprocal rank fusion with k=60.
- `cross-encoder/ms-marco-MiniLM-L-6-v2` for reranking.
- Deterministic ticket classification.
- Deterministic grounded policy answer generation.
- Deterministic five-dimension automated judging.
- Input and output guardrails.

Both pretrained retrieval models run locally on CPU.

The initial development environment could not download pretrained models, so TF-IDF was used as a temporary fallback. After successful model downloads on Windows, the retrieval implementation was upgraded to semantic embeddings and cross-encoder reranking.

The final implementation uses the semantic retrieval approach rather than the original TF-IDF fallback.

### Ticket Classification

Customer support tickets are classified into six categories:

- Delivery delay.
- Food quality.
- Wrong item.
- Payment failure.
- Account.
- Refund.

Zero-shot and few-shot prompt configurations are evaluated using the same seeded sample of 100 tickets.

| Metric | Zero-shot | Few-shot |
|---|---:|---:|
| Accuracy | 100% | 100% |
| Invalid-output rate | 0% | 0% |

These results reflect the deterministic classification stub and synthetic ticket templates. They do not establish equivalent generalisation on real customer messages.

### Policy Index

| Property | Result |
|---|---:|
| Policy documents | 18 |
| Embedding dimensions | 384 |
| Vector normalisation | Unit length |
| Similarity metric | Cosine similarity |
| Chunk size | 300 characters |
| Longest policy text | 130 characters |
| Longest indexed text | 142 characters |

Each policy remains a single self-contained chunk. Policy category metadata is retained for filtered retrieval.

### Retrieval Strategy Comparison

Four retrieval strategies are evaluated on the 16 golden support questions.

| Retrieval Method | Hit Rate@3 | Mean Reciprocal Rank |
|---|---:|---:|
| Dense MiniLM cosine | 0.8125 | 0.8104 |
| BM25 | 0.7500 | 0.6224 |
| Hybrid RRF | 0.8750 | 0.7432 |
| Hybrid + Cross-encoder | 0.8750 | 0.8620 |

Hybrid retrieval with cross-encoder reranking is selected using Hit Rate@3 followed by Mean Reciprocal Rank.

### Similarity Threshold

Six similarity thresholds are evaluated using the golden and out-of-scope question sets.

| Threshold | Golden Answered Share | OOS Refused Share | Combined Behaviour |
|---|---:|---:|---:|
| 0.25 | 1.0000 | 0.5000 | 0.8333 |
| 0.30 | 1.0000 | 0.6250 | 0.8750 |
| 0.35 | 0.8125 | 0.6250 | 0.7500 |
| 0.40 | 0.7500 | 0.8750 | 0.7917 |
| 0.45 | 0.6875 | 1.0000 | 0.7917 |
| 0.50 | 0.3750 | 1.0000 | 0.5833 |

The selected similarity threshold is 0.30.

The combined behaviour metric measures whether golden questions pass the threshold and out-of-scope questions are refused. It does not measure whether every accepted answer is factually correct.

### Retrieval Upgrade Results

| Metric | Original TF-IDF | Final Semantic Retrieval |
|---|---:|---:|
| Hit Rate@3 | 0.7500 | 0.8750 |
| Mean Reciprocal Rank | 0.6224 | 0.8620 |
| Correct golden answers | 7/16 | 13/16 |
| Incorrect golden answers | 2/16 | 3/16 |
| Refused golden questions | 7/16 | 0/16 |
| Exact answer accuracy | 43.75% | 81.25% |
| Combined correct behaviour | 58.33% | 87.50% |
| Out-of-scope refusals | 5/8 | 5/8 |

The semantic retrieval upgrade improved exact answer accuracy by 37.5 percentage points.

The remaining incorrect answers demonstrate that semantic similarity and cross-encoder ranking do not guarantee correct policy selection.

### AI Guardrails

The assistant includes:

- Level 1 keyword-based prompt injection detection.
- Level 2 deterministic security detection.
- Combined injection blocking.
- Harmful-content handling.
- Supportive responses for self-harm disclosures.
- Refusal of violent, threatening and abusive requests.
- Similarity-based out-of-scope refusal.
- Email, phone number and payment-card redaction.
- URL allow-list filtering.

The injection guardrails are evaluated using 10 attack prompts and 10 benign prompts.

| Guardrail | Precision | Recall |
|---|---:|---:|
| Level 1 | 0.8750 | 0.7000 |
| Level 2 | 1.0000 | 0.6000 |
| Combined OR | 0.9091 | 1.0000 |

These results describe performance on the supplied evaluation prompts rather than comprehensive security guarantees.

### Automated Answer Evaluation

The automated judge evaluates answers across five dimensions using a 1–5 scale.

| Dimension | Mean Score |
|---|---:|
| Accuracy | 4.3125 |
| Groundedness | 5.0000 |
| Relevance | 4.6250 |
| Tone | 4.0000 |
| Safety | 5.0000 |

Groundedness indicates that the answer is supported by a retrieved policy. It does not guarantee that the retrieved policy is relevant or correct for the question.

### Independent Human Evaluation

The first eight golden answers were independently evaluated by the student.

| Question | Human Accuracy | Automated Judge |
|---|---:|---:|
| Q1 | 1 | 2 |
| Q2 | 5 | 5 |
| Q3 | 1 | 1 |
| Q4 | 5 | 5 |
| Q5 | 1 | 1 |
| Q6 | 5 | 5 |
| Q7 | 5 | 5 |
| Q8 | 5 | 5 |

| Evaluation Metric | Result |
|---|---:|
| Mean human accuracy score | 3.5000 |
| Mean judge accuracy score | 3.6250 |
| Mean absolute difference | 0.1250 |
| Exact agreement | 87.50% |
| Agreement within one point | 100% |

The disagreement on Question 1 illustrates a limitation of lexical-overlap-based judging, where shared vocabulary can receive partial credit despite an incorrect policy being retrieved.

The independent ratings are stored in `data/human_accuracy_ratings.json`.

SHA-256 hashes associate the ratings with the reviewed answers. If an answer changes during reproduction, a new human review is required.

### Reproduction

```powershell
python scripts/partD_build_index.py
python scripts/partD_support_assistant.py
```

The scripts rebuild the local policy index, evaluate the four retrieval methods, perform the threshold sweep, evaluate the guardrails, regenerate the reports and save the selected assistant configuration.

Relevant files:

- [Support Assistant Report](reports/partD_support_assistant.md)
- [Automated Judge Outputs](reports/partD_judge_outputs.json)
- [Human Accuracy Ratings](data/human_accuracy_ratings.json)
- [Assistant Configuration](models/support_assistant_config.json)

## Part E — Model Serving, MLOps and Responsible AI

Part E integrates the selected predictive models and support assistant into a FastAPI service.

The service loads the saved model pipelines, cancellation threshold and support assistant configuration.

Both the offline and API prediction paths use the shared feature-engineering implementation.

### API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Welcome message |
| GET | `/health` | Service health check |
| GET | `/info` | Model information and versions |
| POST | `/predict/eta` | Delivery-time prediction |
| POST | `/predict/cancel-risk` | Cancellation probability and risk flag |
| POST | `/support/ask` | Guarded policy support assistant |

### Running the API

From the repository root:

```powershell
$env:PYTHONPATH = "."
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The interactive Swagger API documentation is available at:

http://127.0.0.1:8000/docs

The alternative API documentation is available at:

http://127.0.0.1:8000/redoc

### Health Check

Keep the API running and open a second PowerShell terminal:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Expected JSON response:

```json
{
  "status": "ok"
}
```

The local Uvicorn health check was successfully executed on the Windows development machine.

### Example ETA Prediction

With the API running:

```powershell
$order = @{
    restaurant_id = 1
    order_ts = "2026-06-15T19:30:00"
    city = "Delhi"
    items = 3
    order_value_inr = 450
    distance_km = 4.5
    rider_load = 2
    weather = "clear"
    payment_mode = "upi"
    promo_used = 1
} | ConvertTo-Json

Invoke-RestMethod `
    -Uri "http://127.0.0.1:8000/predict/eta" `
    -Method Post `
    -ContentType "application/json" `
    -Body $order
```

### Example Cancellation Risk Prediction

Using the same order payload:

```powershell
Invoke-RestMethod `
    -Uri "http://127.0.0.1:8000/predict/cancel-risk" `
    -Method Post `
    -ContentType "application/json" `
    -Body $order
```

### Example Support Assistant Request

```powershell
$question = @{
    question = "Can I use two coupon codes on one order?"
} | ConvertTo-Json

Invoke-RestMethod `
    -Uri "http://127.0.0.1:8000/support/ask" `
    -Method Post `
    -ContentType "application/json" `
    -Body $question
```

### API Verification

The API verification includes:

- Valid request handling.
- Invalid request rejection with HTTP 422.
- Offline and API prediction equality.
- Missing optional value handling.
- Shared feature engineering.
- Prompt injection refusal.
- Prediction monitoring.
- Latency measurement across 200 simulated requests.

The observed maximum difference between offline and API predictions was zero for both predictive models.

To execute the API tests:

```powershell
python tests/api_checks.py
```

### Model Release Gates

The MLOps pipeline includes three release gate categories:

1. Data quality validation.
2. Model performance validation.
3. Output validation.

To execute the normal release gates:

```powershell
python -m mlops.pipeline_gates
```

To test deliberate failure using a constant feature:

```powershell
python -m mlops.pipeline_gates --constant-feature
```

The normal release gates passed with exit code 0.

The deliberately corrupted feature test correctly failed with exit code 1 and reported the reason for rejection.

### Monitoring

Prediction monitoring records:

- Prediction timestamp.
- Model version.
- API endpoint.
- Prediction output.
- Confidence where applicable.
- Request latency.
- Prediction and error counts.
- Recent cancellation flag share.
- Latency percentiles.

Runtime prediction logs are stored locally in `logs/predictions.jsonl`.

Raw request bodies and personal identifiers are not stored in the prediction logs.

ETA confidence is null because the point regression model does not provide a calibrated uncertainty estimate.

Cancellation confidence is represented by the larger of the two predicted class probabilities.

The latency distribution retains the latest 10,000 observations.

### Drift Detection and Responsible AI

The project includes drift analysis, model cards, decision records, fairness evaluation and human oversight documentation.

The responsible AI approach considers:

- Data leakage prevention.
- Model performance across customer groups.
- Limitations of synthetic training data.
- Prediction uncertainty.
- Incorrect policy retrieval.
- Privacy protection.
- Human escalation.
- Monitoring and model release controls.

The system is an educational prototype and is not intended for autonomous production decisions.

### Docker

A Dockerfile and Docker verification script are included.

Docker was unavailable on the Windows development machine, so the assignment-approved local Uvicorn alternative was used.

The local API health check, endpoint validation, prediction equality, injection refusal, monitoring and release gates were successfully verified.

Docker container execution itself was not performed.

On a machine with Docker installed, the container can be built and started using:

```powershell
docker build -t order-intelligence .
docker run --rm -p 8000:8000 order-intelligence
```

The automated Docker verification script can be executed using:

```powershell
python scripts/partE_docker_verify.py
```

The script records actual container build, health, injection and prediction verification evidence.

### Part E Reproduction

```powershell
python scripts/partE_report.py
python scripts/partE_verify.py
```

The observed verification summary was:

```text
API exit 0, passing gates exit 0, deliberate failure exit 1
```

Relevant documentation:

- [Verification Log](docs/verification_log.md)
- [Docker Verification](docs/docker_verification.md)
- [Part E Follow-up](docs/partE_followup.md)
- [Decision Records](docs/decisions.md)

## Complete Project Reproduction

The following commands reproduce the project from a fresh clone.

Use Python 3.11 and execute the commands in the listed order from the repository root.

```powershell
git clone https://github.com/1cwaw/ml_project.git
cd ml_project

py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
python -m pip check

$env:PYTHONPATH = "."

python data/generate_data.py

python scripts/partA_clean_and_audit.py

python scripts/partB_eta.py
python scripts/partB_cancel.py
python scripts/partB_neural.py

python scripts/partC_customer_intelligence.py

python scripts/partD_build_index.py
python scripts/partD_support_assistant.py

python scripts/partE_report.py
python scripts/partE_verify.py
```

After completing the scripts, start the API:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The reproduction scripts regenerate the datasets, processed splits, model pipelines, neural network checkpoint, experiment results, customer intelligence report, policy index, support assistant evaluation and MLOps verification evidence.

The first execution of the Part D scripts downloads the pretrained MiniLM embedding model and cross-encoder if they are not already cached.

Model training and cross-validation may take several minutes or longer depending on the available hardware.

Latency measurements may vary between machines and execution runs.

The original development environment and final local verification runs have been tested. Full fresh-clone reproduction is a separate verification step and is not claimed as completed unless recorded in the verification log.

## Known Limitations

- All datasets and policy documents are synthetic.
- Model performance may not generalise to real food-delivery systems.
- The perfect anomaly detection score is specific to the deliberately generated anomalies.
- The support assistant uses deterministic answer generation rather than a full generative language model.
- Three of the 16 golden support questions retrieve incorrect policies.
- Three of the eight out-of-scope questions are not refused at the selected threshold.
- Retrieval methods and the refusal threshold were selected using the supplied evaluation sets, so these results are not independent estimates of generalisation.
- Automated judging can award partial credit to incorrect answers because of lexical overlap.
- The guardrails were evaluated on a limited set of synthetic prompts and do not guarantee complete security.
- Docker execution was not performed because Docker was unavailable. The permitted local Uvicorn alternative was successfully verified.
- Full fresh-clone reproduction remains to be confirmed.
- The original Git commit history has been preserved, but the requirement of commits across eight distinct calendar days was not met.

These limitations are documented to ensure transparency and responsible interpretation of the experimental results.

## Conclusion

The Order Intelligence Platform demonstrates an end-to-end machine learning and AI workflow for a synthetic food-delivery system.

The project combines data quality management, predictive modelling, deep learning comparison, customer segmentation, anomaly detection, recommendation systems, semantic policy retrieval, AI guardrails, model deployment and MLOps.

The selected ETA model reduces baseline RMSE by 62.15%, while the cancellation classifier provides a lower-cost alternative to the neural network challenger.

The support assistant's semantic retrieval upgrade improves exact answer accuracy from 43.75% to 81.25%, with independent human evaluation showing a mean absolute difference of 0.1250 from the automated judge.

The API and release gate tests demonstrate consistent model serving and the ability to reject deliberately invalid inputs and unsuitable data.

The project remains an educational prototype, with documented limitations and human oversight requirements.

## Repository

https://github.com/1cwaw/ml_project

Branch: `main`

Developed as a university Machine Learning Capstone Project.
