import json
import os
import platform
import subprocess
from pathlib import Path

import joblib
import numpy as np
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature

from pipeline.validate import gate

ROOT = Path(__file__).resolve().parents[1]

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001"))
mlflow.set_experiment("pet-notice-classification")

commit = subprocess.check_output(
    ["git", "rev-parse", "HEAD"],
    cwd=ROOT,
    text=True
).strip()

registered = {}

for version in ["baseline", "candidate"]:

    report_path = ROOT / "artifacts" / f"{version}_report.json"
    model_path = ROOT / "artifacts" / f"{version}.joblib"

    report = json.loads(report_path.read_text(encoding="utf-8"))
    model = joblib.load(model_path)

    with mlflow.start_run(run_name=version) as run:

        mlflow.log_params({
            "model_type": version,
            "python_version": platform.python_version(),
            "preprocessing": str(model.named_steps["features"]),
            "classifier_params": json.dumps(
                model.named_steps["classifier"].get_params(),
                default=str
            ),
            "classifier": type(model.named_steps["classifier"]).__name__,
            "seed": report["seed"],
            "train_sha256": report["train_sha256"],
            "eval_sha256": report["eval_sha256"],
            "git_commit": commit,
            "quality_threshold": 0.75
        })

        mlflow.log_metrics({
            "accuracy": report["accuracy"],
            "f1_macro": report["f1_macro"],
            "invalid_pass_rate": (
                report["invalid_passed"] / report["invalid_cases"]
            )
        })

        mlflow.set_tag(
            "quality_gate",
            "PASS" if gate(report) else "FAIL"
        )

        mlflow.set_tags({
            "git_commit": commit,
            "eval_sha256": report["eval_sha256"],
            "train_sha256": report["train_sha256"]
        })

        mlflow.log_artifact(str(report_path))

        example = np.array(["Пропала собака в районе парка"])

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name=version,
            input_example=example,
            signature=infer_signature(
                example, model.predict(example)
            )
        )

        registered_model = mlflow.register_model(
            model_uri=model_info.model_uri,
            name="pet-notice-classifier"
        )

        registered[version] = {
            "run_id": run.info.run_id,
            "registry_version": str(registered_model.version)
        }

        print(f"{version}: registered version {registered_model.version}")

(ROOT / "artifacts" / "registry_versions.json").write_text(
    json.dumps(registered, indent=2),
    encoding="utf-8"
)

print("MLflow tracking completed")
