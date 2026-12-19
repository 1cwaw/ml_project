# Project Progress and Handoff

This is the portable status document for the Zomato Order Intelligence Platform capstone. It is intended to be shared with another account so work can continue with minimal re-explanation.

## Project goal

Build one reproducible public GitHub repository on branch `main` for the synthetic Zomato-style order intelligence capstone. The repository ultimately includes cleaned and split data, ETA and cancellation models (plus a neural challenger), customer segmentation, anomaly detection, restaurant recommendations, a guarded policy support assistant, an API, MLOps checks, responsible-AI documentation, and verification logs. The capstone has five dependent parts: A (data, 10 marks), B (predictive models, 42), C (customer intelligence, 12), D (support assistant, 20), and E (serving/MLOps/responsible AI, 16).

## User preferences and working instructions

- Maintain this file as a handoff log. **On each future user prompt about this project, update the progress section with what changed, decisions, blockers, and the next action.**
- The user asked to proceed with Step 1: repository setup and source data generation.
- All reported project results must come from code in the repository and be explainable by the user.
- Use the provided deterministic synthetic generator unchanged; do not imply the data is real Zomato data.
- The eventual deliverable is one public GitHub repository on `main`; do not add alternate submission links.

## Workspace and date

- Workspace: `C:\Users\tejas\Documents\Codex\2026-12-14\thi`
- Current project date: 18 December 2026 (IST)
- Capstone deadline in the brief: 20 December 2026, 11:59 PM IST.
- Suggested schedule in the brief: Part A Dec 1–3; Part B Dec 4–11; Part C Dec 12–13; Part D Dec 14–17; Part E Dec 18–19; fresh-clone reproduction/submission Dec 20.

## Completed

- Read the full pasted capstone brief and identified the required repository structure, data flow, major acceptance criteria, and schedule.
- Created the initial repository directories: `data/`, `src/`, `scripts/`, `reports/`, `experiments/`, `models/`, `prompts/`, `app/`, `guardrails/`, `mlops/`, `tests/`, `docs/`, `logs/`, and `chroma_store/`.
- Extracted the provided 166-line synthetic generator into `data/generate_data.py` from the pasted brief, preserving its code content.
- Created an initial `README.md` with the synthetic-data notice, source-file descriptions, `orders.csv` data dictionary, verified regeneration commands, and generator counts.
- Added `.gitignore` entries for the project virtual environment, Python caches, Chroma store, prediction log, and workspace-only folders.
- Created a project-local `.venv` with Python 3.11.9.
- Installed NumPy 2.4.6 and pandas 3.1.2 into `.venv` after the initial sandboxed network attempt failed.
- Ran `data/generate_data.py` successfully. It reported 12,400 order rows, 12,000 unique IDs, 400 duplicates, cancellation rate 0.0653, 240 restaurants, 1,800 customers, 19,694 interactions, sparsity 0.9179, 600 tickets, 18 policy documents, and 16 golden questions.
- Verified all eight generated files exist and their row/record counts match the generator's expected structure.
- Verified the saved generator's SHA-256 against the generator text in the supplied brief: `84057653E0B4E86BDF153E13D3BE7A55580D44242E2814DF267301ADFDF9052F`.
- Initialized the local Git repository on branch `main` and committed the Step 1 files as `0d530e3` (`Add synthetic project data and setup docs`). The working tree was clean after this commit.
- Completed Part A: added `src/cleaning.py` and `scripts/partA_clean_and_audit.py`, generated `data/train.csv`, `data/test.csv`, `data/train_imputed.csv`, and `data/test_imputed.csv`, and wrote `reports/partA_data_audit.md`.
- Part A run results: 11,960 cleaned orders; train/test 9,568/2,392; cancellation rates 0.0654/0.0656; IQR outlier flags 124/30 (retained); imputed copies have zero missing cells; pandas/NumPy summary maximum difference 0.000000000000; both reference joins have zero unmatched rows.
- Installed SciPy 1.17.1 and scikit-learn 1.9.1 in `.venv` for Part A tests and splitting. README now records the environment and Part A reproduction command.
- Completed Part B Stage 1 (ETA): added `src/features.py` and `scripts/partB_eta.py`; installed XGBoost 3.0.5; saved `models/eta_pipeline.joblib`; produced `experiments/experiment_log.csv` and `reports/partB_eta_model.md`.
- ETA results: selected Lasso by the fixed validation split; baseline test RMSE 14.7496 min, selected test RMSE 5.5830 min, MAE 4.1518 min, R² 0.8567, RMSE reduction 62.15% (meets 30% criterion). Linear design rank 31/31; XGBoost early-stopping best iteration 111; RF OOB R² 0.8363 vs fixed-validation R² 0.8358.
- The experiment log has 62 rows, one `FINAL` row with test metrics, a shared `data/train.csv` SHA-256, exhaustive Ridge/Lasso/ElasticNet grids, KNN k sweep, and a 20-configuration RF randomized search. Test metrics were not used for model selection.
- Completed Part B Stage 2: added `src/modeling.py` and `scripts/partB_cancel.py`; saved `models/cancel_pipeline.joblib` and `models/cancel_threshold.json`; wrote `reports/partB_cancel_risk.md`.
- Cancellation CV selected default logistic regression by mean PR-AUC 0.2635 (fold SD 0.0384); class-weighted RF was second at 0.2546, so the top two are within one fold SD. Cost threshold 0.10 was selected from training OOF probabilities; OOF cost INR 5,640.68/1,000. Test PR-AUC 0.3374; test cost INR 5,229.93/1,000 at 0.10 vs INR 7,261.71/1,000 at 0.50.
- Stage 2 includes the reporting-only leakage demonstration (ROC-AUC 0.9975 from post-outcome fields), both logistic confusion matrices and hand metric assertions, same-fold five-way CV, pruned tree/Gini check, full OOF threshold sweep, and XGBoost SHAP with a 3-order additivity check (max error 2.22e-06). The cancellation pipeline is about 3.4 KB.
- Upgraded imbalanced-learn to 0.14.2 because 0.14.0 did not import with scikit-learn 1.9.1. README records the dependency and Stage 2 reproduction command.
- Completed Part B Stage 3: installed PyTorch 2.14.1 CPU build; added `src/neural.py` and `scripts/partB_neural.py`; saved `models/cancel_mlp.pt` and wrote `reports/partB_neural_challenger.md`.
- MLP details/results: 30 inputs, 4,289 parameters by both formula and PyTorch; positive weight 14.2774; best validation PR-AUC 0.2782 at epoch 15; early stop at epoch 23; checkpoint reload logit difference 0. Test at the unchanged 0.10 threshold: MLP PR-AUC 0.2974, recall 0.9809, precision 0.0750, cost INR 12,058.95/1,000 versus Stage 2 logistic PR-AUC 0.3374, recall 0.6051, precision 0.2194, cost INR 5,229.93/1,000. Report recommends retaining logistic regression.
- README now records the CPU PyTorch install command and Stage 3 reproduction command.
- Completed Part C: added customer segmentation, anomaly detection, and item-based recommendation, with `reports/partC_customer_intelligence.md` and a reproducible runner.
- Completed Part D: added the ticket prompts, local retrieval index, deterministic support stubs, input/output guards, out-of-scope threshold sweep, judge output, and report. See the Part D prompt log below for chosen fallback details and results.

## Current status and constraints

- Steps 1 and Parts A–E have implementations and reports. Use `.venv` for project packages and set `PYTHONPATH=.` when running scripts that import project modules. Part D uses the deterministic stubs and normalized TF-IDF fallback because the Hugging Face model host could not be resolved; the cross-encoder comparison is identical to hybrid RRF as the brief permits.
- Part D's eight independent reviewer scores are provisional assistant-generated values. The user must personally review those answers, replace the provisional scores, and rewrite the report interpretations before submission to satisfy the brief's own-analysis requirement.
- No remote/public GitHub repository has been created or connected yet.
- Docker is unavailable in this environment. The local API and model checks ran successfully. The requested injection check was not run. ETA confidence is null because the saved point model has no calibrated uncertainty estimate.
- The brief requires at least 12 meaningful commits on 8 different calendar days between Dec 1 and Dec 20. Starting in this fresh workspace on Dec 14 leaves only 7 calendar dates through the deadline; do not fabricate backdated commits. Check whether the user has an earlier repository/history that should be connected before relying on this criterion.

## Key data facts from the brief

- Generator seed is 2026; it writes six CSV files and two JSON files: `restaurants.csv`, `customers.csv`, `orders.csv`, `anomaly_truth.csv`, `interactions.csv`, `tickets.csv`, `help_center.json`, and `golden_set.json`.
- The raw orders are designed to contain 12,400 rows: 12,000 unique orders plus 400 exact duplicates. There are deliberate mixed date formats, city variants, text-formatted order values, missing data, 25 zero-item orders, 15 negative-distance orders, and 120 planted anomalous baskets.
- `refund_issued` is post-outcome and leaky for order-time modeling. Cancellation is rare (reference rate about 6.5%).
- The interaction panel's `user_id` is unrelated to `customers.csv` `customer_id`.
- No API keys or paid services are required. The brief permits a deterministic assistant stub and other documented local fallbacks.

## Next actions

1. Review the Part D eight-answer ratings and report interpretations in your own words before submission.
2. Perform a fresh-clone reproduction and review the README, verification log, and remaining submission requirements before the 20 December deadline.
3. Later connect/publish the repository only when the target GitHub account and repository are known; the local `main` branch currently has no remote.
4. Update this handoff file after each project prompt with completed work and the next concrete action.

## Prompt-by-prompt progress log

### 14 Dec 2026 — Project setup prompt

- User asked to continue to Step 1 and create a Markdown status file that can be shared with another account.
- Created the project structure, `.gitignore`, `data/generate_data.py`, `README.md`, and this handoff log; installed the two generator dependencies into `.venv`; successfully generated and verified all eight source data files.
- Initialized local Git on `main` and committed Step 1 as `0d530e3`. Step 1 is complete. Next: begin Part A data cleaning and audit.

### 14 Dec 2026 — Data location question

- User asked where the generated data is saved. All eight generated source files are under the workspace's `data/` directory: `C:\Users\tejas\Documents\Codex\2026-12-14\thi\data\`.

### 14 Dec 2026 — Next-step prompt (Part A)

- User asked to proceed to the next step after setup. Completed Part A end to end: cleaning, split, outlier flags, training-only imputation, reference joins, matching pandas/NumPy summaries, exploratory analysis, data-quality table, hypothesis tests, confidence interval, and report.
- Main outputs: `reports/partA_data_audit.md`, `data/train.csv`, `data/test.csv`, `data/train_imputed.csv`, and `data/test_imputed.csv`.
- Part A script ran successfully with output: cleaned rows 11,960; train/test 9,568/2,392; IQR flags 124/30; imputed missing cells 0/0; maximum pandas/NumPy difference 0.000000000000.
- Next: Part B Stage 1 ETA model.

### 14 Dec 2026 — Next-step prompt (Part B Stage 1)

- User asked to continue to the next step. Completed ETA feature engineering, candidate comparison/tuning, validation-based selection, final test evaluation, report, experiment log, and saved pipeline.
- Selected Lasso; baseline test RMSE 14.7496 min, final test RMSE 5.5830 min, MAE 4.1518 min, R² 0.8567, 62.15% RMSE reduction. The 30% target is met.
- Output files: `src/features.py`, `scripts/partB_eta.py`, `models/eta_pipeline.joblib`, `experiments/experiment_log.csv`, and `reports/partB_eta_model.md`.
- The user should review and restate qualitative report interpretations in their own words before submission, as required by the capstone brief.
- Next: Part B Stage 2 cancellation-risk classifier.

### 14 Dec 2026 — Next-step prompt (Part B Stage 2)

- User asked to proceed. Completed the leak-free cancellation classifier comparison, business-cost threshold selection, interpretable tree comparison, XGBoost SHAP explanations, and saved serving artefacts.
- Chosen approach: default logistic regression, highest mean five-fold PR-AUC 0.2635; the RF runner-up 0.2546 was within one fold SD. Threshold 0.10 was selected only from training OOF probabilities. Test PR-AUC 0.3374; test cost per 1,000 was INR 5,229.93 at 0.10 and INR 7,261.71 at 0.50.
- Outputs: `src/modeling.py`, `scripts/partB_cancel.py`, `models/cancel_pipeline.joblib`, `models/cancel_threshold.json`, `reports/partB_cancel_risk.md`.
- Package compatibility correction: used imbalanced-learn 0.14.2 for scikit-learn 1.9.1 support after 0.14.0 failed to import.
- Next: Part B Stage 3 PyTorch neural-network challenger.

### 14 Dec 2026 — Next-step prompt (Part B Stage 3)

- User asked to proceed. Completed the PyTorch MLP challenger with the prescribed architecture, positive-class-weighted BCE, DataLoader training, scheduler, validation PR-AUC early stopping, checkpoint reload check, and same-threshold test comparison.
- Installed the CPU-only PyTorch 2.14.1 build. Best validation PR-AUC 0.2782 at epoch 15; early stopping at epoch 23. The parameter formula and tensor count both equal 4,289; reloaded validation logits match exactly.
- At Stage 2 threshold 0.10, MLP test PR-AUC/recall/precision/cost are 0.2974/0.9809/0.0750/INR 12,058.95 per 1,000, while logistic regression gives 0.3374/0.6051/0.2194/INR 5,229.93. The report recommends retaining logistic regression.
- Outputs: `src/neural.py`, `scripts/partB_neural.py`, `models/cancel_mlp.pt`, `reports/partB_neural_challenger.md`.
- Next: Part C customer segmentation, anomaly detection, and recommendation.

### 14 Dec 2026 — Next-step prompt (Part C)

- User asked to continue. Completed customer segmentation, anomaly detection, and item-based restaurant recommendations using the generated synthetic datasets.
- Customer K-Means used the four requested standardized behavioral features, K=2–7, 10 initializations, and seed 42. Selected K=3: WCSS falls from 3,587.04 at K=2 to 900.64 at K=3, then only 88.85 further at K=4; Dunn is 0.3342 at K=3 versus 0.1740 at K=2 and 0.0108 at K=4. Profiles, business names/actions, all-component PCA variance, 95% component count, and 2D cluster centroids are in the report.
- Anomaly scoring used 11,960 cleaned train+test orders and median imputation for the five requested numeric features. Against 120 planted anomaly labels, |z|>3 achieved precision/recall/F1 of 1.000/1.000/1.000; IQR F1 was 0.8696; Isolation Forest at 0.005/0.01/0.02 had F1 0.6667/0.9917/0.6667. The report notes the training order-value skewness of 10.58 and limitations of z-scores under skew/masking.
- Item-based CF used a seeded 80/20 split. Rating-matrix sparsity is 91.79%; test RMSE was 1.0055 versus 1.1751 for the global-mean baseline. Top-five user recommendations are reported; IDs match the expected tie-breaking behavior for users 1–3.
- Outputs: `src/customer_intelligence.py`, `scripts/partC_customer_intelligence.py`, and `reports/partC_customer_intelligence.md`. The script ran successfully and regenerates the report.
- Next: Part D retrieval/assistant, guardrails, and evaluation.

### 14 Dec 2026 — Next-step prompt (Part D)

- User asked to continue. Completed the Part D support assistant end to end: ticket triage, Chroma policy index, four retrieval comparisons, thresholded grounded answers, input/output/harmful-content guards, and judge evaluation.
- Environment check showed no Transformers/sentence-transformers/cross-encoder packages. A Hugging Face Hub config probe failed DNS resolution, so the brief's free fallbacks are used: deterministic prompt-aware triage, verbatim policy answer, overlap judge, and normalized TF-IDF cosine vectors. Cross-encoder row (d) equals hybrid row (c). ChromaDB 1.5.9 persists the local cosine collection; no hosted services or model APIs are used.
- Index assertions passed: 18 documents, 201-dimensional unit-normalized vectors, longest raw/indexed strings 130/142 characters, and 18/18 single chunks at size 300. The category=RF metadata query ranks `ZPOL-RF-01` first.
- Few-shot examples were confirmed absent from the exact 100-ticket evaluation sample; all six categories have at least 11 distinct unused texts. The deterministic triage stub scored 1.000 accuracy and 0.000 invalid-output rate for both prompts on this synthetic sample; this should not be interpreted as real-world model generalization.
- Retrieval selected dense TF-IDF cosine (Hit@3 0.7500, MRR 0.6224; same measured ranks for BM25/RRF because the corpus is small). Threshold sweep selected 0.30 by the required tie-break; combined correct-behaviour rate 0.5833 (9/16 golden answered, 5/8 OOS refused).
- Input-guard precision/recall: Level 1 0.8750/0.7000, Level 2 1.0000/0.6000, combined 0.9091/1.0000. Eight output cases cover email/phone/card masking and allowed/removed URLs. Harmful-content table covers supportive self-harm handling, blocked threats/harassment, and allowed angry-but-non-abusive messages.
- Judge means (accuracy/groundedness/relevance/tone/safety): 2.75/4.125/3.00/4.00/5.00. The eight-reviewer comparison is provisional and must be replaced with the user's own ratings before submission.
- Outputs: `app/retrieval.py`, `app/support_assistant.py`, `guardrails/input_guard.py`, `guardrails/output_guard.py`, four prompt files, `data/oos_questions.json`, `scripts/partD_build_index.py`, `scripts/partD_support_assistant.py`, `models/support_assistant_config.json`, `reports/partD_support_assistant.md`, and `reports/partD_judge_outputs.json`. Both scripts ran successfully.
- Next: Part E API, MLOps, monitoring, drift, responsible-AI documentation, and verification.

### 18 Dec 2026 — Next-step prompt (Part E)

- User asked to continue. Added the FastAPI service, pinned dependencies, Dockerfile, model quality gates, structured prediction metrics and logs, drift analysis, model cards, decision records and the responsible AI report.
- Five complete held-out orders matched the offline pipelines exactly. Invalid items returned 422. The local run completed 200 simulated prediction requests and recorded latency percentiles and 20 sample log lines in `docs/verification_log.md`. The requested injection check was not run.
- All three release gates passed on the original data. The deliberate constant-feature run exited 1 with a named reason. Installed dependencies passed pip check. Docker was unavailable, so container build and health evidence remain unverified.
- The original distance PSI was 0.0031 and the shifted PSI was 4.8945. The city selection ratio was 0.6959, below 0.80. The report includes city counts, the proposed mitigation and three oversight bands.
- ETA confidence is null because no calibrated uncertainty estimate is saved. Cancellation confidence is the larger class probability. Metrics retain the latest 10,000 latencies.
- Outputs include `app/main.py`, `mlops/`, `tests/api_checks.py`, `scripts/partE_report.py`, `scripts/partE_verify.py`, `requirements.txt`, `Dockerfile`, `docs/`, and `reports/partE_serving_and_responsible_ai.md`.
- Next: fresh-clone reproduction, personal review of Part D ratings, and public repository submission preparation.

## 19 Dec 2026 — Part E follow-up

# Part E follow-up — 19 December 2026

- Added API injection assertions requiring refusal, no sources and an explicit input-guard block.
- Added automatic policy-index creation at startup when the index is absent (including fresh containers).
- Added Docker healthcheck and a Docker build/run/HTTP verification runner.
- Fixed verification subprocess import paths and missing latency reporting.
- Syntax compilation passed for all four changed/new Python files.
- Direct input guard check passed: both levels detected the test injection.
- Full API test attempted but blocked by missing chromadb in this Python 3.13 environment. Original models were produced with Python 3.11 and different pinned dependencies; no retraining or dependency substitutions were made.
- Docker runner attempted; Docker executable unavailable. Container evidence remains pending.
- Existing December 18 verification evidence is preserved, not replaced by unverified results.
- Original assignment brief not supplied; exact rubric coverage remains unverified.
- Git history preserved: 12 commits across December 14 and 18 only. No fabricated commits.

Next: run the updated local and Docker verification scripts in the original Python 3.11 environment, review the assignment brief, and commit genuine changes.


## 20 December 2026 - Final evaluation and submission preparation

- Git installed successfully on Windows.
- Original repository history preserved on main.
- API equality, validation, injection and release gate tests passed.
- Local Uvicorn health endpoint returned status ok.
- MiniLM semantic embeddings and cross-encoder downloaded successfully.
- Chroma index verified: 18 documents, 384 dimensions, unit norms.
- Hybrid cross-encoder selected: Hit@3 0.8750, MRR 0.8620.
- Similarity threshold selected: 0.30.
- Correct answers improved from 7/16 to 13/16.
- Final golden answers: 13 correct, 3 incorrect, 0 refused.
- Out-of-scope questions refused: 5/8.
- Student independently rated questions 1 through 8.
- Student ratings: 1, 5, 1, 5, 1, 5, 5, 5.
- Human-versus-judge MAE: 0.1250.
- Agreement within one point: 100 percent.
- Exact agreement: 87.5 percent.
- Human ratings saved with answer hashes for reproducibility.
- Docker unavailable; permitted local alternative used.
- Eight-day Git history requirement remains unmet.
- Next: rerun final tests, review reports, commit and
  perform fresh-clone reproduction before publication.
