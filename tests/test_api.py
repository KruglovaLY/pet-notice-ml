import json
import hashlib
import importlib
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

api = importlib.import_module("service.app")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def release(tmp_path, monkeypatch):
    # Изолированный тестовый релиз, без зависимости от MLflow.
    model_dir = tmp_path / "artifacts/releases/vtest"
    model_dir.mkdir(parents=True)

    model_path = model_dir / "model.joblib"

    shutil.copyfile(
        ROOT / "artifacts/candidate.joblib", model_path
    )

    report = json.loads(
        (ROOT / "artifacts/candidate_report.json")
        .read_text(encoding="utf-8")
    )

    metadata = {
        "model_name": "pet-notice-classifier",
        "registry_version": "ci-test",
        "accuracy": report["accuracy"],
        "f1_macro": report["f1_macro"],
        "model_path": "artifacts/releases/vtest/model.joblib",
        "model_sha256": hashlib.sha256(
            model_path.read_bytes()
        ).hexdigest()
    }

    (tmp_path / "artifacts/release.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )

    monkeypatch.setattr(api, "ROOT", tmp_path)
    return model_path


@pytest.fixture
def client(release):
    with TestClient(api.app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_version(client):
    assert client.get("/version").json()["model_version"] == "ci-test"


@pytest.mark.parametrize("text,label", [
    ("Пропала собака, помогите найти", "lost"),
    ("Нашли собаку, ищем хозяина", "found"),
    ("Продам новый поводок для собаки", "other")
])
def test_prediction(client, text, label):
    response = client.post("/predict", json={"text": text})
    assert response.status_code == 200
    assert response.json()["label"] == label
    assert 0 <= response.json()["confidence"] <= 1


@pytest.mark.parametrize("payload", [
    {"text": ""},
    {"text": "   "},
    {"text": None},
    {"text": 123},
    {"text": "a" * 2001},
    {}
])
def test_invalid_input(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_monitoring(client):
    client.post("/predict", json={"text": "Пропала собака"})
    client.post("/predict", json={"text": ""})

    result = client.get("/metrics").json()

    assert result["requests_total"] == 2
    assert result["errors_total"] == 1
    assert result["server_errors_total"] == 0
    assert result["error_rate"] == 0.5


def test_checksum(release):
    with release.open("ab") as f:
        f.write(b"modified")

    with pytest.raises(RuntimeError, match="Model checksum mismatch"):
        with TestClient(api.app):
            pass
