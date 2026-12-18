# Verification log

## API and local monitoring

Command python tests/api_checks.py

Exit status 0

    GET /, /health, /info and POST /support/ask returned 200
    Five offline comparisons passed. Max ETA difference 0, cancellation difference 0
    Invalid items=0 returned 422. Optional missing values were imputed. Both pipelines start with build_features
    200 simulated requests completed. LATENCY_200_MS {"p50": 16.07549993786961, "p95": 18.00739506725222, "p99": 18.688032149802893}
    Monitoring {"total_predictions": 213, "total_errors": 1, "last_100_cancel_flag_share": 0.4, "latency_ms": {"p50": 16.113500110805035, "p95": 18.165679927915335, "p99": 18.75171602703631}}
    Sample log lines
    {"timestamp": "2026-12-18T14:23:15.046992+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 50.215923152454494, "confidence": null, "latency_ms": 15.1774}
    {"timestamp": "2026-12-18T14:23:15.066457+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.20625706025576854, "flag": true}, "confidence": 0.7937429397442315, "latency_ms": 15.4982}
    {"timestamp": "2026-12-18T14:23:15.088689+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 57.50880276592956, "confidence": null, "latency_ms": 15.5773}
    {"timestamp": "2026-12-18T14:23:15.105046+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.007455771561886358, "flag": false}, "confidence": 0.9925442284381136, "latency_ms": 14.9786}
    {"timestamp": "2026-12-18T14:23:15.129338+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 58.1244862726469, "confidence": null, "latency_ms": 16.1135}
    {"timestamp": "2026-12-18T14:23:15.151132+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.019345795005892036, "flag": false}, "confidence": 0.9806542049941079, "latency_ms": 17.7701}
    {"timestamp": "2026-12-18T14:23:15.172341+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 59.15186952482527, "confidence": null, "latency_ms": 15.0574}
    {"timestamp": "2026-12-18T14:23:15.195879+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.011092385118416908, "flag": false}, "confidence": 0.9889076148815831, "latency_ms": 16.4379}
    {"timestamp": "2026-12-18T14:23:15.215201+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 37.374355437531776, "confidence": null, "latency_ms": 15.1062}
    {"timestamp": "2026-12-18T14:23:15.239009+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.5299211725391472, "flag": true}, "confidence": 0.5299211725391472, "latency_ms": 15.5857}
    {"timestamp": "2026-12-18T14:23:15.259695+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 50.215923152454494, "confidence": null, "latency_ms": 16.294}
    {"timestamp": "2026-12-18T14:23:15.281824+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.20625706025576854, "flag": true}, "confidence": 0.7937429397442315, "latency_ms": 15.9471}
    {"timestamp": "2026-12-18T14:23:15.303732+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 57.50880276592956, "confidence": null, "latency_ms": 16.1958}
    {"timestamp": "2026-12-18T14:23:15.322489+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.007455771561886358, "flag": false}, "confidence": 0.9925442284381136, "latency_ms": 15.974}
    {"timestamp": "2026-12-18T14:23:15.347832+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 58.1244862726469, "confidence": null, "latency_ms": 15.4332}
    {"timestamp": "2026-12-18T14:23:15.371814+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.019345795005892036, "flag": false}, "confidence": 0.9806542049941079, "latency_ms": 17.3772}
    {"timestamp": "2026-12-18T14:23:15.391418+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 59.15186952482527, "confidence": null, "latency_ms": 15.9881}
    {"timestamp": "2026-12-18T14:23:15.415737+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.011092385118416908, "flag": false}, "confidence": 0.9889076148815831, "latency_ms": 17.0453}
    {"timestamp": "2026-12-18T14:23:15.439305+00:00", "model_version": "eta-lasso-v1", "endpoint": "/predict/eta", "prediction": 37.374355437531776, "confidence": null, "latency_ms": 17.9859}
    {"timestamp": "2026-12-18T14:23:15.464233+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.5299211725391472, "flag": true}, "confidence": 0.5299211725391472, "latency_ms": 18.6873}

Latency for the 200 simulated requests in milliseconds

| P50 | P95 | P99 |
| --- | --- | --- |
| 16.0755 | 18.0074 | 18.6880 |

P99 shows the experience of slow requests that an average can hide.

The requested injection check was not run. The local checks cover endpoint responses, validation and prediction parity.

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
