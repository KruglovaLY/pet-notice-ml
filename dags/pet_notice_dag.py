from pathlib import Path
from datetime import datetime, timezone

from airflow import DAG
from airflow.models.param import Param
from airflow.operators.bash import BashOperator

ROOT = Path(__file__).resolve().parents[1]

with DAG(
    dag_id="pet_notice_ml_pipeline",
    description="ML lifecycle for pet notice classification",
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    params={
        "version": Param(
            "candidate",
            type="string",
            enum=["baseline", "candidate"]
        )
    },
    tags=["mlops", "pet-notice"]
) as dag:

    prepare = BashOperator(
        task_id="prepare",
        bash_command='"$PET_ML_PYTHON" -m pipeline.prepare',
        cwd=str(ROOT)
    )

    evaluate = BashOperator(
        task_id="evaluate",
        bash_command=(
            '"$PET_ML_PYTHON" -m pipeline.evaluate && '
            '"$PET_ML_PYTHON" -m pipeline.track'
        ),
        cwd=str(ROOT)
    )

    validate = BashOperator(
        task_id="validate",
        bash_command=(
            '"$PET_ML_PYTHON" -m pipeline.validate '
            '--version "$PET_VERSION"'
        ),
        env={"PET_VERSION": "{{ params.version }}"},
        append_env=True,
        cwd=str(ROOT)
    )

    publish = BashOperator(
        task_id="publish",
        bash_command=(
            '"$PET_ML_PYTHON" -m pipeline.publish '
            '--version "$PET_VERSION"'
        ),
        env={"PET_VERSION": "{{ params.version }}"},
        append_env=True,
        cwd=str(ROOT)
    )

    prepare >> evaluate >> validate >> publish
