"""Возврат к ранее проверенной версии модели."""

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
NAME = "pet-notice-classifier"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True)
    args = parser.parse_args()

    mlflow.set_tracking_uri(
        os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")
    )

    client = MlflowClient()
    version = client.get_model_version(NAME, args.version)
    run = client.get_run(version.run_id)

    if run.data.tags.get("quality_gate") != "PASS":
        raise SystemExit("ROLLBACK BLOCKED: quality gate FAIL")

    report_file = mlflow.artifacts.download_artifacts(
        run_id=version.run_id,
        artifact_path=f'{run.data.params["model_type"]}_report.json'
    )

    report = json.loads(
        Path(report_file).read_text(encoding="utf-8")
    )

    if not gate(report):
        raise SystemExit("ROLLBACK BLOCKED: invalid report")

    model = mlflow.sklearn.load_model(
        f"models:/{NAME}/{args.version}"
    )

    for case in report["predictions"]:
        if predict(model, case["text"]) != case["predicted"]:
            raise SystemExit("ROLLBACK BLOCKED: prediction mismatch")

    directory = ROOT / "artifacts/releases" / f"v{args.version}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "model.joblib"
    joblib.dump(model, path)

    release = {
        "model_name": NAME,
        "registry_version": args.version,
        "run_id": version.run_id,
        "accuracy": report["accuracy"],
        "f1_macro": report["f1_macro"],
        "model_path": str(path.relative_to(ROOT)),
        "model_sha256": sha256(path)
    }

    client.set_registered_model_alias(
        NAME, "champion", args.version
    )

    tmp = ROOT / "artifacts/release.tmp"
    tmp.write_text(json.dumps(release, indent=2))
    tmp.replace(ROOT / "artifacts/release.json")

    print(f"ROLLBACK SUCCESS: version {args.version}")


if __name__ == "__main__":
    main()
