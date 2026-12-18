"""Process-local prediction metrics and structured prediction records."""

from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Lock

import numpy as np


class PredictionMonitor:
    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.total_predictions = 0
        self.total_errors = 0
        self.cancel_flags = deque(maxlen=100)
        self.latencies_ms = deque(maxlen=10000)
        self.lock = Lock()

    def record(self, endpoint: str, version: str, prediction: object,
               confidence: float | None, latency_ms: float) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": version,
            "endpoint": endpoint,
            "prediction": prediction,
            "confidence": confidence,
            "latency_ms": round(latency_ms, 4),
        }
        with self.lock:
            self.total_predictions += 1
            self.latencies_ms.append(latency_ms)
            if endpoint == "/predict/cancel-risk":
                self.cancel_flags.append(bool(prediction["flag"]))
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as log:
                log.write(json.dumps(record, allow_nan=False) + "\n")

    def error(self) -> None:
        with self.lock:
            self.total_errors += 1

    def snapshot(self) -> dict:
        with self.lock:
            latencies = np.asarray(self.latencies_ms, dtype=float)
            percentiles = {
                f"p{p}": float(np.percentile(latencies, p)) if len(latencies) else None
                for p in (50, 95, 99)
            }
            return {
                "total_predictions": self.total_predictions,
                "total_errors": self.total_errors,
                "last_100_cancel_flag_share": (
                    sum(self.cancel_flags) / len(self.cancel_flags) if self.cancel_flags else None
                ),
                "latency_ms": percentiles,
            }
