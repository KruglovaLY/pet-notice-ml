import hashlib
import os
import json
import logging
import time
import math
import uuid

from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator, ConfigDict

ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    release = json.loads(
        (ROOT / os.getenv("PET_ML_RELEASE_PATH", "artifacts/release.json"))
        .read_text(encoding="utf-8")
    )

    model_path = (ROOT / release["model_path"]).resolve()

    if not model_path.is_relative_to(
        (ROOT / "artifacts/releases").resolve()
    ):
        raise RuntimeError("Invalid model path")

    checksum = hashlib.sha256(model_path.read_bytes()).hexdigest()

    if checksum != release["model_sha256"]:
        raise RuntimeError("Model checksum mismatch")

    app.state.model = joblib.load(model_path)
    app.state.release = release
    app.state.requests = 0
    app.state.errors = 0
    app.state.server_errors = 0
    app.state.latencies = deque(maxlen=1000)

    yield


app = FastAPI(
    title="Pet Notice ML API",
    description="Классификация объявлений о домашних животных",
    version="1.0.0",
    lifespan=lifespan
)


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(
        min_length=1,
        max_length=int(os.getenv("PET_ML_MAX_TEXT_LENGTH", "2000")),
        strict=True
    )

    @field_validator("text")
    @classmethod
    def validate_text(cls, value):
        if not value.strip():
            raise ValueError("Empty text")
        return value.strip()


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    return JSONResponse(
        status_code=422,
        content={"detail": "Invalid input"}
    )


@app.middleware("http")
async def monitoring(request: Request, call_next):
    started = time.perf_counter()
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    status = 500

    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        latency = (time.perf_counter() - started) * 1000

        if request.url.path == "/predict":
            app.state.requests += 1
            app.state.errors += int(status >= 400)
            app.state.server_errors += int(status >= 500)
            app.state.latencies.append(latency)

            logger.info(json.dumps({
                "event": "prediction_request",
                "result": getattr(request.state, "result", None),
                "request_id": request_id,
                "status": status,
                "latency_ms": round(latency, 2),
                "model_version": app.state.release["registry_version"]
            }))


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/version")
def version():
    release = app.state.release
    return {
        "model_name": release["model_name"],
        "model_version": release["registry_version"],
        "accuracy": release["accuracy"],
        "f1_macro": release["f1_macro"]
    }


@app.post("/predict")
def predict(payload: PredictionRequest, request: Request):
    model = app.state.model

    label = str(model.predict([payload.text])[0])
    confidence = float(
        model.predict_proba([payload.text])[0].max()
    )

    request.state.result = {
        "label": label,
        "input_chars": len(payload.text)
    }

    return {
        "request_id": request.state.request_id,
        "label": label,
        "confidence": round(confidence, 4),
        "model_version": app.state.release["registry_version"]
    }


@app.get("/metrics")
async def metrics():
    n = app.state.requests
    values = sorted(app.state.latencies)

    p95 = (
        values[math.ceil(len(values) * 0.95) - 1]
        if values else 0
    )

    return {
        "requests_total": n,
        "errors_total": app.state.errors,
        "server_errors_total": app.state.server_errors,
        "error_rate": app.state.errors / n if n else 0,
        "latency_p95_ms": round(p95, 2)
    }
