"""Изолированный релиз для CI, без подключения MLflow."""

import json
import shutil
from pathlib import Path

from pipeline.validate import gate
from pipeline.evaluate import sha256

ROOT = Path(__file__).resolve().parents[1]
artifacts = ROOT / "artifacts"

if (artifacts / "release.json").exists():
    raise SystemExit("Existing release will not be overwritten")

report = json.loads(
    (artifacts / "candidate_report.json")
    .read_text(encoding="utf-8")
)

if not gate(report):
    raise SystemExit("Quality gate FAIL")

directory = artifacts / "releases/vci"
directory.mkdir(parents=True, exist_ok=True)

model_path = directory / "model.joblib"
shutil.copyfile(artifacts / "candidate.joblib", model_path)

release = {
    "model_name": "pet-notice-classifier",
    "registry_version": "ci-test",
    "accuracy": report["accuracy"],
    "f1_macro": report["f1_macro"],
    "model_path": str(model_path.relative_to(ROOT)),
    "model_sha256": sha256(model_path)
}

(artifacts / "release.json").write_text(
    json.dumps(release, indent=2),
    encoding="utf-8"
)
