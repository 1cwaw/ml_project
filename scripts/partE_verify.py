"""Capture local API and release-gate evidence for the handoff."""

from pathlib import Path
import os
import json
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run(args):
    completed = subprocess.run([sys.executable, *args], cwd=ROOT, text=True,
                               env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, encoding="utf-8", errors="replace")
    return completed.returncode, completed.stdout + completed.stderr


def main():
    api_status, api_output = run(["tests/api_checks.py"])
    pass_status, pass_output = run(["-m", "mlops.pipeline_gates"])
    fail_status, fail_output = run(["-m", "mlops.pipeline_gates", "--constant-feature"])
    latency_line = next((line for line in api_output.splitlines() if "LATENCY_200_MS " in line), None)
    latency = json.loads(latency_line.split("LATENCY_200_MS ", 1)[1]) if latency_line else {}
    docker = shutil.which("docker")
    docker_note = (
        "Docker executable was found. Build and health evidence must be recorded after a local container run."
        if docker else "Docker is unavailable in this environment. The Dockerfile was written and the service was exercised with the local test client."
    )
    text = [
        "# Verification log", "",
        "## API and local monitoring", "",
        "Command python tests/api_checks.py", "",
        f"Exit status {api_status}", "", "    " + api_output.strip().replace("\n", "\n    "), "",
        "Latency for the 200 simulated requests in milliseconds", "",
        "| P50 | P95 | P99 |", "| --- | --- | --- |",
        "| " + " | ".join(f"{latency[key]:.4f}" if key in latency else "not measured" for key in ("p50", "p95", "p99")) + " |", "",
        "P99 shows the experience of slow requests that an average can hide.", "",
        ("API injection check passed." if api_status == 0 and "API injection check passed" in api_output else "API injection check not verified; inspect output above."), "",
        "ETA confidence is null because the point regression model has no calibrated uncertainty estimate. Cancellation confidence is the larger of the two class probabilities.", "",
        "## Release gates", "",
        "Command python -m mlops.pipeline_gates", "",
        f"Exit status {pass_status}", "", "    " + pass_output.strip().replace("\n", "\n    "), "",
        "Command python -m mlops.pipeline_gates --constant-feature", "",
        f"Exit status {fail_status}", "", "    " + fail_output.strip().replace("\n", "\n    "), "",
        "The minority share minimum is configurable because cancellation is rare and its natural rate can change.", "",
        "## Container", "", docker_note, "",
        "The container commands are docker build -t order-intelligence . and docker run -p 8000:8000 order-intelligence. The health endpoint is /health.", "",
    ]
    (ROOT / "docs" / "verification_log.md").write_text("\n".join(text), encoding="utf-8")
    print(f"API exit {api_status}, passing gates exit {pass_status}, deliberate failure exit {fail_status}")
    if api_status != 0 or pass_status != 0 or fail_status == 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
