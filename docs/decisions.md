# Decision records

## Shared feature construction

The training and service paths need consistent order features. Both saved pipelines begin with the same feature builder and retain training restaurant counts. Requests can use the fitted pipelines directly. New feature definitions require retraining and a parity check.

## Cancellation threshold

Cancelled orders are rare and missed cancellations have a higher assumed cost. The team selected 0.10 using training out-of-fold costs. This increases the number of orders offered confirmation. Review actual contact costs and customer outcomes before changing the threshold.

## Support implementation

The local model download was unavailable. The assistant uses a persisted TF-IDF index and deterministic policy excerpts. The approach is reproducible with the available resources. Its limited vocabulary matching leaves some questions unanswered or retrieves an incorrect policy.

## Human oversight

The team needs a way to prioritize support capacity. Scores below 0.10 receive no action, scores from 0.10 receive a confirmation message, and scores from 0.50 receive a human call. The proposed bands need review against actual staffing and customer outcomes.

## Risk register

| Risk | Effect | Response |
| --- | --- | --- |
| Changes in distance or weather mix | Model performance may fall | Review drift and recent labelled outcomes |
| Small city samples | Fairness estimates may fluctuate | Review counts and longer time windows |
| Missing order features | Estimates may be less accurate | Monitor missingness and review imputation |
| Policy vocabulary mismatch | A wrong policy may be returned | Review failed questions and improve aliases |
| Contact burden | Customers may receive unnecessary messages | Measure contact outcomes and adjust bands |
