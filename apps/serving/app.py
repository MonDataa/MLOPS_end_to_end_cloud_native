"""FastAPI credit-risk service backed by Feast and the registered PyTorch model."""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from feast import FeatureStore
from mlflow.exceptions import MlflowException
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, model_validator


MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:////shared/mlflow/mlflow.db")
MODEL_NAME = "mlops-production-model"
MODEL_STAGE = os.environ.get("MODEL_STAGE", "Production")
FEATURE_STORE_REPO = os.environ.get("FEATURE_STORE_REPO", "/app/feast/feature_repo")
REPORT_ROOT = Path(os.environ.get("MODEL_REPORT_ROOT", "/shared/model_reports"))
FEATURE_COLUMNS = [
    "bureau_score", "open_accounts", "delinquencies_2y", "inquiries_6m",
    "revolving_utilization", "debt_to_income", "annual_income", "years_employed",
    "loan_amount", "loan_term_months", "interest_rate", "requested_payment",
    "loan_to_income", "installment_to_income", "payments_late_12m",
    "late_payment_rate_12m", "months_since_last_late", "previous_defaults",
    "credit_history_risk_score", "employment_status", "housing_status", "purpose",
]
NUMERIC_FEATURES = FEATURE_COLUMNS[:-3]

PREDICTION_REQUESTS = Counter("mlops_prediction_requests_total", "Prediction requests received.")
PREDICTION_ERRORS = Counter("mlops_prediction_errors_total", "Prediction requests that failed.")
FEAST_FALLBACKS = Counter("mlops_feature_fallbacks_total", "Predictions using default features.")
PREDICTION_LATENCY = Histogram("mlops_prediction_latency_seconds", "Prediction request latency.")

model: mlflow.pyfunc.PyFuncModel | None = None
store: FeatureStore | None = None
feature_defaults: dict[str, object] = {}
fairness_report: dict[str, object] = {}


class PredictionRequest(BaseModel):
    customer_id: int | None = None
    user_id: int | None = None

    @model_validator(mode="after")
    def require_customer_id(self) -> "PredictionRequest":
        if self.customer_id is None and self.user_id is None:
            raise ValueError("customer_id is required")
        return self

    @property
    def entity_id(self) -> int:
        return int(self.customer_id if self.customer_id is not None else self.user_id)


def load_json(path: Path) -> dict[str, object]:
    if not path.exists():
        logging.warning("Report %s is missing", path)
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_registered_model() -> mlflow.pyfunc.PyFuncModel:
    client = mlflow.tracking.MlflowClient()
    if MODEL_STAGE.lower() in {"candidate", "latest", "latest-run"}:
        versions = list(client.search_model_versions(f"name='{MODEL_NAME}'"))
        if not versions:
            raise RuntimeError(f"No version of {MODEL_NAME} is registered")
        version = max(versions, key=lambda item: int(item.version))
    else:
        version = client.get_model_version_by_alias(MODEL_NAME, MODEL_STAGE.lower())
    return mlflow.pyfunc.load_model(version.source)


def ensure_model() -> mlflow.pyfunc.PyFuncModel | None:
    global model
    if model is None:
        try:
            model = load_registered_model()
            logging.info("Loaded %s stage %s", MODEL_NAME, MODEL_STAGE)
        except (MlflowException, RuntimeError, OSError):
            logging.exception("Registered model is not available yet")
    return model


def fetch_features(customer_id: int) -> tuple[pd.DataFrame, bool]:
    if store is None:
        online = pd.DataFrame()
    else:
        refs = [f"credit_risk_features:{column}" for column in FEATURE_COLUMNS]
        try:
            online = store.get_online_features(
                features=refs, entity_rows=[{"customer_id": customer_id}]
            ).to_df()
        except Exception:
            logging.exception("Feast lookup failed for customer %s", customer_id)
            online = pd.DataFrame()
    if online.empty:
        features = pd.DataFrame([feature_defaults]).reindex(columns=FEATURE_COLUMNS)
        features[NUMERIC_FEATURES] = features[NUMERIC_FEATURES].astype(float)
        return features, True
    features = online.reindex(columns=FEATURE_COLUMNS).copy()
    used_defaults = False
    for column in FEATURE_COLUMNS:
        if pd.isna(features.at[0, column]):
            features.at[0, column] = feature_defaults.get(column)
            used_defaults = True
    features[NUMERIC_FEATURES] = features[NUMERIC_FEATURES].astype(float)
    return features, used_defaults


def risk_band(probability: float) -> str:
    if probability >= 0.70:
        return "high"
    if probability >= 0.40:
        return "medium"
    return "low"


def predict(request: PredictionRequest) -> dict[str, object]:
    loaded = ensure_model()
    if loaded is None:
        raise HTTPException(status_code=503, detail="model not loaded yet")
    PREDICTION_REQUESTS.inc()
    with PREDICTION_LATENCY.time():
        try:
            customer_id = request.entity_id
            features, used_defaults = fetch_features(customer_id)
            if used_defaults:
                FEAST_FALLBACKS.inc()
            probability = float(np.asarray(loaded.predict(features)).reshape(-1)[0])
            reasons = loaded.unwrap_python_model().explain(features)
            return {
                "customer_id": customer_id,
                "default_probability": probability,
                "risk_band": risk_band(probability),
                "used_feature_defaults": used_defaults,
                "top_reason_codes": reasons,
            }
        except Exception as exc:
            PREDICTION_ERRORS.inc()
            logging.exception("Prediction failed")
            raise HTTPException(status_code=500, detail="prediction failed") from exc


@asynccontextmanager
async def lifespan(_: FastAPI):
    global store, feature_defaults, fairness_report
    logging.basicConfig(level=logging.INFO)
    mlflow.set_tracking_uri(MLFLOW_URI)
    feature_defaults = load_json(REPORT_ROOT / "feature_defaults.json")
    fairness_report = load_json(REPORT_ROOT / "fairness_report.json")
    try:
        store = FeatureStore(repo_path=FEATURE_STORE_REPO)
    except Exception:
        logging.exception("Feast repository is unavailable")
        store = None
    ensure_model()
    yield


app = FastAPI(title="Credit Risk API", version="1.0.0", lifespan=lifespan)


@app.get("/healthz")
def healthz():
    if ensure_model() is None:
        raise HTTPException(status_code=503, detail="model not loaded yet")
    return {"status": "ok", "model_loaded": True, "use_case": "credit_default_risk"}


@app.post("/predict")
def predict_endpoint(request: PredictionRequest):
    return predict(request)


@app.post("/explain")
def explain_endpoint(request: PredictionRequest):
    return predict(request)


@app.get("/fairness")
def fairness_endpoint():
    return fairness_report


@app.get("/metrics")
def metrics_endpoint():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
