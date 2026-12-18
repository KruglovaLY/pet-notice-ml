"""Выпуск модели только после успешной проверки качества."""

import argparse
import json
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

from pipeline.validate import gate
from pipeline.evaluate import predict, sha256

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "pet-notice-classifier"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--version",
        choices=["baseline", "candidate"],
        default="candidate"
    )
    args = parser.parse_args()

    artifacts = ROOT / "artifacts"

    report = json.loads(
        (artifacts / f"{args.version}_report.json")
        .read_text(encoding="utf-8")
    )

    # Блокируем выпуск некачественной модели.
    if not gate(report):
        print("PUBLISH BLOCKED: Quality gate FAIL")
        raise SystemExit(1)

    # Проверяем версии исходных данных.
    if report["train_sha256"] != sha256(ROOT / "data/train.csv"):
        raise SystemExit("Train data version mismatch")

    if report["eval_sha256"] != sha256(ROOT / "eval/cases.jsonl"):
        raise SystemExit("Eval data version mismatch")

    registry = json.loads(
        (artifacts / "registry_versions.json")
        .read_text(encoding="utf-8")
    )

    entry = registry[args.version]
    version = entry["registry_version"]

    mlflow.set_tracking_uri(
        os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")
    )

    client = MlflowClient()
    run = client.get_run(entry["run_id"])

    if run.data.tags.get("quality_gate") != "PASS":
        raise SystemExit("Registry quality gate mismatch")

    if abs(run.data.metrics["accuracy"] - report["accuracy"]) > 1e-9:
        raise SystemExit("Registry metric mismatch")

    model = mlflow.sklearn.load_model(
        f"models:/{MODEL_NAME}/{version}"
    )

    # Проверяем зарегистрированную модель на eval-наборе.
    for case in report["predictions"]:
        if predict(model, case["text"]) != case["predicted"]:
            raise SystemExit("Registry prediction mismatch")

    # Сохраняем артефакт для будущего FastAPI-сервиса.
    model_dir = artifacts / "releases" / f"v{version}"
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "model.joblib"
    joblib.dump(model, model_path)

    release = {
        "model_name": MODEL_NAME,
        "registry_version": version,
        "run_id": entry["run_id"],
        "accuracy": report["accuracy"],
        "f1_macro": report["f1_macro"],
        "model_path": str(model_path.relative_to(ROOT)),
        "model_sha256": sha256(model_path)
    }

    # Назначаем рабочую версию в Model Registry.
    client.set_registered_model_alias(
        MODEL_NAME, "champion", version
    )

    temp = artifacts / "release.tmp"
    temp.write_text(
        json.dumps(release, indent=2),
        encoding="utf-8"
    )
    temp.replace(artifacts / "release.json")

    print(f"PUBLISHED: version {version}, alias champion")


if __name__ == "__main__":
    main()
