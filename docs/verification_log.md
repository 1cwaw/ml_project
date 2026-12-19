# Verification log

## API and local monitoring

Command python tests/api_checks.py

Exit status 0

    API injection check passed: refused, no sources, input guard blocked
    GET /, /health, /info and POST /support/ask returned 200
    Five offline comparisons passed. Max ETA difference 0, cancellation difference 0
    Invalid items=0 returned 422. Optional missing values were imputed. Both pipelines start with build_features
    200 simulated requests completed. LATENCY_200_MS {"p50": 10.12790000095265, "p95": 20.258480012125766, "p99": 66.1844389997713}
    Monitoring {"total_predictions": 214, "total_errors": 1, "last_100_cancel_flag_share": 0.4, "latency_ms": {"p50": 10.270250000758097, "p95": 24.512169993977285, "p99": 72.58619300133435}}
    Sample log lines
    {"timestamp": "2026-12-19T21:09:53.459760+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 50.215923152454494, "confidence": null, "latency_ms": 9.619}
    {"timestamp": "2026-12-19T21:09:53.472222+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.20625706025576854, "flag": true}, "confidence": 0.7937429397442315, "latency_ms": 8.6102}
    {"timestamp": "2026-12-19T21:09:53.485034+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 57.50880276592956, "confidence": null, "latency_ms": 10.2706}
    {"timestamp": "2026-12-19T21:09:53.497273+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.007455771561886358, "flag": false}, "confidence": 0.9925442284381136, "latency_ms": 9.2029}
    {"timestamp": "2026-12-19T21:09:53.509445+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 58.1244862726469, "confidence": null, "latency_ms": 8.7062}
    {"timestamp": "2026-12-19T21:09:53.521988+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.019345795005892036, "flag": false}, "confidence": 0.9806542049941079, "latency_ms": 9.1421}
    {"timestamp": "2026-12-19T21:09:53.530311+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 59.15186952482527, "confidence": null, "latency_ms": 8.8237}
    {"timestamp": "2026-12-19T21:09:53.545077+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.011092385118416908, "flag": false}, "confidence": 0.9889076148815831, "latency_ms": 7.4944}
    {"timestamp": "2026-12-19T21:09:53.550424+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 37.374355437531776, "confidence": null, "latency_ms": 9.0314}
    {"timestamp": "2026-12-19T21:09:53.569456+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.5299211725391472, "flag": true}, "confidence": 0.5299211725391472, "latency_ms": 9.0723}
    {"timestamp": "2026-12-19T21:09:53.580680+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 50.215923152454494, "confidence": null, "latency_ms": 9.5492}
    {"timestamp": "2026-12-19T21:09:53.592239+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.20625706025576854, "flag": true}, "confidence": 0.7937429397442315, "latency_ms": 8.5708}
    {"timestamp": "2026-12-19T21:09:53.603278+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 57.50880276592956, "confidence": null, "latency_ms": 8.3957}
    {"timestamp": "2026-12-19T21:09:53.614313+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.007455771561886358, "flag": false}, "confidence": 0.9925442284381136, "latency_ms": 8.5371}
    {"timestamp": "2026-12-19T21:09:53.625318+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 58.1244862726469, "confidence": null, "latency_ms": 8.2721}
    {"timestamp": "2026-12-19T21:09:53.637354+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.019345795005892036, "flag": false}, "confidence": 0.9806542049941079, "latency_ms": 8.8805}
    {"timestamp": "2026-12-19T21:09:53.649905+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 59.15186952482527, "confidence": null, "latency_ms": 9.2598}
    {"timestamp": "2026-12-19T21:09:53.662773+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.011092385118416908, "flag": false}, "confidence": 0.9889076148815831, "latency_ms": 10.3571}
    {"timestamp": "2026-12-19T21:09:53.675819+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 37.374355437531776, "confidence": null, "latency_ms": 14.3393}
    {"timestamp": "2026-12-19T21:09:53.687151+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.5299211725391472, "flag": true}, "confidence": 0.5299211725391472, "latency_ms": 9.2205}

Latency for the 200 simulated requests in milliseconds

| P50 | P95 | P99 |
| --- | --- | --- |
| 10.1279 | 20.2585 | 66.1844 |

P99 shows the experience of slow requests that an average can hide.

API injection check passed.

ETA confidence is null because the point regression model has no calibrated uncertainty estimate. Cancellation confidence is the larger of the two class probabilities.

## Release gates

Command python -m mlops.pipeline_gates

Exit status 0

    {
      "data_quality": {
        "pass": true,
        "reasons": [],
        "metrics": {
          "feature_count": 30,
          "minority_share": 0.06542642140468227
        }
      },
      "model": {
        "pass": true,
        "reasons": [],
        "metrics": {
          "eta_rmse": 5.5829956675343135,
          "baseline_rmse": 14.749624085190185,
          "pr_auc": 0.33740943730461204,
          "positive_rate": 0.06563545150501672
        }
      },
      "output": {
        "pass": true,
        "reasons": [],
        "metrics": {
          "eta_count": 2392,
          "label_count": 2392
        }
      }
    }

Command python -m mlops.pipeline_gates --constant-feature

Exit status 1

    {
      "data_quality": {
        "pass": false,
        "reasons": [
          "Constant processed feature positions: [0]"
        ],
        "metrics": {
          "feature_count": 30,
          "minority_share": 0.06542642140468227
        }
      },
      "model": {
        "pass": true,
        "reasons": [],
        "metrics": {
          "eta_rmse": 5.5829956675343135,
          "baseline_rmse": 14.749624085190185,
          "pr_auc": 0.33740943730461204,
          "positive_rate": 0.06563545150501672
        }
      },
      "output": {
        "pass": true,
        "reasons": [],
        "metrics": {
          "eta_count": 2392,
          "label_count": 2392
        }
      }
    }

The minority share minimum is configurable because cancellation is rare and its natural rate can change.

## Container

Docker is unavailable in this environment. The Dockerfile was written and the service was exercised with the local test client.

The container commands are docker build -t order-intelligence . and docker run -p 8000:8000 order-intelligence. The health endpoint is /health.

## Local Uvicorn verification

Docker is not installed on the Windows development machine.
The assignment-approved local Uvicorn alternative was used.

Command:
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

Health check:
Invoke-RestMethod http://127.0.0.1:8000/health

Actual output:
status
------
ok

Result: PASS. The locally served API returned the expected health status.
