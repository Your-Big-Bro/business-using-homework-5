"""Airflow DAG: мониторинг дрифта и автоматическое переобучение модели.

Логика:
  check_drift  - считает PSI и KS по текущим данным, пишет artifacts/drift_report.json
  decide       - ветвление: переобучать или пропустить
  retrain      - PyCaret подбирает лучшую модель, логирует эксперименты в MLflow
  register     - регистрирует модель в MLflow Registry и переводит в Staging
  skip         - пустая ветка, если дрифт ниже порога

Расписание: раз в сутки, плюс запуск по требованию.
"""
from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator, PythonOperator

PROJECT_DIR = Path(os.getenv("PROJECT_DIR", "/opt/airflow/project"))
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"


def _run_module(module: str) -> str:
    """Запускает модуль проекта отдельным процессом и возвращает хвост вывода."""
    result = subprocess.run(
        ["python", "-m", module],
        cwd=str(PROJECT_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    print(result.stdout[-4000:])
    if result.returncode != 0:
        print(result.stderr[-4000:])
        raise RuntimeError(f"модуль {module} завершился с кодом {result.returncode}")
    return result.stdout


def check_drift() -> str:
    """Считает дрифт и возвращает решение для ветвления."""
    _run_module("src.drift")
    report = json.loads((ARTIFACTS_DIR / "drift_report.json").read_text(encoding="utf-8"))
    decision = "retrain" if report["needs_retraining"] else "skip"
    print(
        f"максимальный PSI {report['max_psi']} у признака {report['max_psi_feature']}, "
        f"порог {report['psi_threshold']}, решение: {decision}"
    )
    return decision


def decide_branch(**context) -> str:
    """Читает решение из XCom и выбирает ветку: retrain или skip."""
    return context["ti"].xcom_pull(task_ids="check_drift")


def retrain() -> str:
    """Переобучение через PyCaret с логированием в MLflow."""
    return _run_module("src.train_pycaret")


def register() -> str:
    """Регистрация модели в MLflow Registry со стадией Staging."""
    return _run_module("src.register_model")


default_args = {
    "owner": "mlops",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}

with DAG(
    dag_id="credit_retraining_pipeline",
    description="Дрифт -> переобучение через PyCaret -> регистрация в MLflow",
    default_args=default_args,
    start_date=datetime(2026, 11, 1),
    schedule="@daily",
    catchup=False,
    max_active_runs=1,
    tags=["mlops", "drift", "retraining", "dz5"],
    doc_md=__doc__,
) as dag:
    check = PythonOperator(
        task_id="check_drift",
        python_callable=check_drift,
    )

    decide = BranchPythonOperator(
        task_id="decide_retraining",
        python_callable=decide_branch,
    )

    retrain_task = PythonOperator(
        task_id="retrain",
        python_callable=retrain,
    )

    register_task = PythonOperator(
        task_id="register",
        python_callable=register,
    )

    skip_task = EmptyOperator(task_id="skip")

    check >> decide >> [retrain_task, skip_task]
    retrain_task >> register_task
