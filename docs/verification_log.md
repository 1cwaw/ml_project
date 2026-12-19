# Verification log

## API and local monitoring

Command python tests/api_checks.py

Exit status 0

    API injection check passed: refused, no sources, input guard blocked
    GET /, /health, /info and POST /support/ask returned 200
    Five offline comparisons passed. Max ETA difference 0, cancellation difference 0
    Invalid items=0 returned 422. Optional missing values were imputed. Both pipelines start with build_features
    200 simulated requests completed. LATENCY_200_MS {"p50": 8.752800007641781, "p95": 13.896915000077568, "p99": 15.679685998766207}
    Monitoring {"total_predictions": 214, "total_errors": 1, "last_100_cancel_flag_share": 0.4, "latency_ms": {"p50": 8.767699997406453, "p95": 14.374795003823236, "p99": 55.51050599548054}}
    Sample log lines
    {"timestamp": "2026-12-19T21:52:43.730780+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 50.215923152454494, "confidence": null, "latency_ms": 11.3363}
    {"timestamp": "2026-12-19T21:52:43.739657+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.20625706025576854, "flag": true}, "confidence": 0.7937429397442315, "latency_ms": 7.443}
    {"timestamp": "2026-12-19T21:52:43.750685+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 57.50880276592956, "confidence": null, "latency_ms": 8.1381}
    {"timestamp": "2026-12-19T21:52:43.758300+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.007455771561886358, "flag": false}, "confidence": 0.9925442284381136, "latency_ms": 7.963}
    {"timestamp": "2026-12-19T21:52:43.765176+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 58.1244862726469, "confidence": null, "latency_ms": 7.6201}
    {"timestamp": "2026-12-19T21:52:43.778215+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.019345795005892036, "flag": false}, "confidence": 0.9806542049941079, "latency_ms": 7.6083}
    {"timestamp": "2026-12-19T21:52:43.791926+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 59.15186952482527, "confidence": null, "latency_ms": 10.3072}
    {"timestamp": "2026-12-19T21:52:43.807984+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.011092385118416908, "flag": false}, "confidence": 0.9889076148815831, "latency_ms": 10.0945}
    {"timestamp": "2026-12-19T21:52:43.809999+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 37.374355437531776, "confidence": null, "latency_ms": 7.5784}
    {"timestamp": "2026-12-19T21:52:43.825879+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.5299211725391472, "flag": true}, "confidence": 0.5299211725391472, "latency_ms": 9.1749}
    {"timestamp": "2026-12-19T21:52:43.841713+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 50.215923152454494, "confidence": null, "latency_ms": 9.2479}
    {"timestamp": "2026-12-19T21:52:43.855313+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.20625706025576854, "flag": true}, "confidence": 0.7937429397442315, "latency_ms": 8.6602}
    {"timestamp": "2026-12-19T21:52:43.875607+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 57.50880276592956, "confidence": null, "latency_ms": 9.4047}
    {"timestamp": "2026-12-19T21:52:43.887378+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.007455771561886358, "flag": false}, "confidence": 0.9925442284381136, "latency_ms": 7.6218}
    {"timestamp": "2026-12-19T21:52:43.896109+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 58.1244862726469, "confidence": null, "latency_ms": 7.2773}
    {"timestamp": "2026-12-19T21:52:43.906299+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.019345795005892036, "flag": false}, "confidence": 0.9806542049941079, "latency_ms": 8.3204}
    {"timestamp": "2026-12-19T21:52:43.916885+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 59.15186952482527, "confidence": null, "latency_ms": 9.0443}
    {"timestamp": "2026-12-19T21:52:43.930691+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.011092385118416908, "flag": false}, "confidence": 0.9889076148815831, "latency_ms": 8.3784}
    {"timestamp": "2026-12-19T21:52:43.940331+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 37.374355437531776, "confidence": null, "latency_ms": 7.8151}
    {"timestamp": "2026-12-19T21:52:43.948461+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.5299211725391472, "flag": true}, "confidence": 0.5299211725391472, "latency_ms": 14.7893}
    
    Loading weights:   0%|          | 0/103 [00:00<?, ?it/s]
    Loading weights: 100%|##########| 103/103 [00:00<00:00, 3767.42it/s]
    Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
    
    Loading weights:   0%|          | 0/105 [00:00<?, ?it/s]
    Loading weights: 100%|##########| 105/105 [00:00<00:00, 1884.06it/s]

Latency for the 200 simulated requests in milliseconds

| P50 | P95 | P99 |
| --- | --- | --- |
| 8.7528 | 13.8969 | 15.6797 |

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

Docker is unavailable on the Windows development machine.

Command:
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

Health check:
Invoke-RestMethod http://127.0.0.1:8000/health

Actual output:
status
------
ok

Result: PASS.
