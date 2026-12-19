"""Serve the saved order models and the policy assistant."""

from contextlib import asynccontextmanager
from datetime import datetime
import json
from pathlib import Path
from time import perf_counter
from typing import Literal

import chromadb
import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.retrieval import PolicyRetriever, build_policy_index
from app.support_assistant import REFUSAL_TEXT, SupportAssistant
from mlops.monitoring import PredictionMonitor
from src.features import ETA_FEATURES

ROOT = Path(__file__).resolve().parents[1]
ETA_VERSION = "eta-lasso-v1"
CANCEL_VERSION = "cancel-logistic-v1"
SUPPORT_VERSION = "policy-minilm-v2"


class OrderRequest(BaseModel):
    restaurant_id: int = Field(ge=1)
    order_ts: datetime
    city: str = Field(min_length=1)
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: float | None = Field(default=None, ge=0)
    rider_load: float | None = Field(default=None, ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "cod", "wallet", "card"]
    promo_used: int = Field(ge=0, le=1)

    def frame(self) -> pd.DataFrame:
        row = self.model_dump()
        row["order_ts"] = self.order_ts.isoformat()
        frame = pd.DataFrame([row])
        for column in ("distance_km", "rider_load"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        return frame


class SupportRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


@asynccontextmanager
async def lifespan(application: FastAPI):
    application.state.eta = joblib.load(ROOT / "models" / "eta_pipeline.joblib")
    application.state.cancel = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    application.state.threshold = json.loads(
        (ROOT / "models" / "cancel_threshold.json").read_text(encoding="utf-8")
    )["threshold"]
    application.state.monitor = PredictionMonitor(ROOT / "logs" / "predictions.jsonl")
    try:
        retriever = PolicyRetriever.open(ROOT)
    except (ValueError, chromadb.errors.NotFoundError):
        build_policy_index(ROOT)
        retriever = PolicyRetriever.open(ROOT)

    if retriever is not None:
        config = json.loads((ROOT / "models" / "support_assistant_config.json").read_text(encoding="utf-8"))
        application.state.support = SupportAssistant(
            retriever,
            retrieval_method=config["retrieval_method"],
            threshold=config["threshold"],
            root=ROOT,
        )
    yield


app = FastAPI(title="Order Intelligence Platform", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    if hasattr(request.app.state, "monitor") and request.url.path.startswith(("/predict/", "/support/")):
        request.app.state.monitor.error()
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(exc.errors())})


@app.get("/")
def welcome():
    return {"message": "Welcome to the Order Intelligence Platform"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {
        "eta": {"model": "Lasso", "version": ETA_VERSION, "features": ETA_FEATURES},
        "cancel_risk": {"model": "LogisticRegression", "version": CANCEL_VERSION, "features": ETA_FEATURES},
        "support": {"model": "Policy excerpt", "version": SUPPORT_VERSION},
    }


@app.post("/predict/eta")
def predict_eta(body: OrderRequest, request: Request):
    start = perf_counter()
    monitor = request.app.state.monitor
    try:
        value = float(request.app.state.eta.predict(body.frame())[0])
        monitor.record("/predict/eta", ETA_VERSION, value, None, (perf_counter() - start) * 1000)
        return {"eta_minutes": value, "model_version": ETA_VERSION}
    except Exception:
        monitor.error()
        raise


@app.post("/predict/cancel-risk")
def predict_cancel(body: OrderRequest, request: Request):
    start = perf_counter()
    monitor = request.app.state.monitor
    try:
        probability = float(request.app.state.cancel.predict_proba(body.frame())[0, 1])
        threshold = float(request.app.state.threshold)
        flag = probability >= threshold
        monitor.record(
            "/predict/cancel-risk", CANCEL_VERSION,
            {"cancel_probability": probability, "flag": flag},
            max(probability, 1 - probability), (perf_counter() - start) * 1000,
        )
        return {
            "cancel_probability": probability, "flag": flag,
            "threshold": threshold, "model_version": CANCEL_VERSION,
        }
    except Exception:
        monitor.error()
        raise


@app.post("/support/ask")
def ask_support(body: SupportRequest, request: Request):
    start = perf_counter()
    monitor = request.app.state.monitor
    try:
        assistant = request.app.state.support
        if assistant is None:
            result = {"answer": REFUSAL_TEXT, "refused": True, "sources": [], "guardrail": {}}
        else:
            result = assistant.answer(body.question)
        monitor.record(
            "/support/ask", SUPPORT_VERSION, {"refused": result["refused"]},
            None, (perf_counter() - start) * 1000,
        )
        return result
    except Exception:
        monitor.error()
        raise
