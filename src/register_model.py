"""Этап 4: регистрация моделей в MLflow Model Registry со стадиями.

Что делает:
  1. регистрирует текущую модель (CatBoost из ДЗ 4) как версию со стадией Production,
     если она еще не зарегистрирована;
  2. оценивает кандидата из PyCaret на той же отложенной выборке;
  3. проверяет качество кандидата относительно Production и при прохождении
     проверки переводит его в Staging;
  4. переводит кандидата в Production отдельной функцией, ее вызовет анализ A/B.

Запуск:
    python -m src.register_model

Результаты:
    artifacts/registry_state.json   состояние реестра: версии, стадии, метрики
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import setuptools  # noqa: F401  # distutils для PyCaret на Python 3.12
import mlflow
import mlflow.catboost
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from src.config import (
    ARTIFACTS_DIR,
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_URI,
    MODEL_NAME,
    MODELS_DIR,
    POSITIVE_LABEL,
    TARGET,
)

# Допустимое отставание кандидата от текущей модели на этапе Staging.
# Финальное решение принимает A/B тест, поэтому здесь мягкий порог.
STAGING_TOLERANCE = 0.95

BASELINE_MODEL = MODELS_DIR / "catboost_credit_g_dz4.cbm"
CANDIDATE_MODEL = MODELS_DIR / "best_model_pycaret.pkl"


def _metrics(y_true, y_pred, y_proba) -> dict:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
    }


def _load_holdout() -> tuple[pd.DataFrame, pd.Series]:
    data = pd.read_csv(ARTIFACTS_DIR / "holdout.csv")
    data[TARGET] = data[TARGET].astype(int)  # 1 = bad, так сохранила обучающая выборка
    return data, data[TARGET]


def _eval_baseline(data: pd.DataFrame) -> dict:
    from catboost import CatBoostClassifier

    model = CatBoostClassifier()
    model.load_model(str(BASELINE_MODEL))
    X = data.drop(columns=[TARGET])
    y_pred = model.predict(X).ravel()
    y_proba = model.predict_proba(X)[:, 1]
    return _metrics(data[TARGET].to_numpy(), y_pred, y_proba)


def _eval_candidate(data: pd.DataFrame) -> dict:
    from pycaret.classification import load_model

    model = load_model(str(CANDIDATE_MODEL.with_suffix("")))
    X = data.drop(columns=[TARGET])
    y_pred = model.predict(X)
    proba = model.predict_proba(X)
    classes = list(getattr(model, "classes_", [0, 1]))
    y_proba = proba[:, classes.index(1)]
    return _metrics(data[TARGET].to_numpy(), y_pred, y_proba)


def _ensure_registered(client: MlflowClient) -> None:
    try:
        client.get_registered_model(MODEL_NAME)
    except Exception:  # noqa: BLE001
        client.create_registered_model(MODEL_NAME)


def _latest_version_by_tag(client: MlflowClient, key: str, value: str):
    for version in client.search_model_versions(f"name='{MODEL_NAME}'"):
        if version.tags.get(key) == value and version.current_stage != "Archived":
            return version
    return None


def _log_version(client: MlflowClient, name: str, model_obj, metrics: dict, params: dict,
                 artifact_path: str, role: str) -> str:
    """Логирует модель в отдельный запуск и создает версию в реестре."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    with mlflow.start_run(run_name=f"register-{role}") as run:
        mlflow.log_params(params)
        for key, value in metrics.items():
            mlflow.log_metric(key, float(value))
        mlflow.set_tags({"role": role, "model_name": MODEL_NAME})

        if role == "baseline":
            mlflow.catboost.log_model(model_obj, artifact_path, registered_model_name=MODEL_NAME)
        else:
            mlflow.sklearn.log_model(model_obj, artifact_path, registered_model_name=MODEL_NAME)

        versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        version = max(versions, key=lambda v: int(v.version))
        client.set_model_version_tag(MODEL_NAME, version.version, "role", role)
        client.set_model_version_tag(MODEL_NAME, version.version, "metrics_f1", str(metrics["f1"]))
        client.set_model_version_tag(MODEL_NAME, version.version, "run_id", run.info.run_id)
        return version.version


def promote_to_production(version: str) -> None:
    """Перевод версии в Production с архивацией предыдущей."""
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    client.transition_model_version_stage(
        name=MODEL_NAME, version=version, stage="Production", archive_existing_versions=True
    )
    print(f"версия {version} переведена в Production")


def main() -> int:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    _ensure_registered(client)

    data, _ = _load_holdout()
    print(f"отложенная выборка: {len(data)} строк, доля bad {data[TARGET].mean():.1%}")

    # 1. Текущая модель в Production
    baseline_version = _latest_version_by_tag(client, "role", "baseline")
    if baseline_version is None:
        from catboost import CatBoostClassifier

        baseline_metrics = _eval_baseline(data)
        model = CatBoostClassifier()
        model.load_model(str(BASELINE_MODEL))
        version = _log_version(
            client, MODEL_NAME, model, baseline_metrics,
            {"algorithm": "CatBoost", "source": "ДЗ 4"}, "model", "baseline",
        )
        client.transition_model_version_stage(
            name=MODEL_NAME, version=version, stage="Production", archive_existing_versions=True
        )
        print(f"baseline зарегистрирован: версия {version}, стадия Production, F1 {baseline_metrics['f1']}")
    else:
        baseline_metrics = {"f1": float(baseline_version.tags.get("metrics_f1", "nan"))}
        version = baseline_version.version
        print(f"baseline уже зарегистрирован: версия {version}, стадия {baseline_version.current_stage}")

    # 2. Кандидат из PyCaret
    candidate_metrics = _eval_candidate(data)
    candidate_version = _latest_version_by_tag(client, "role", "candidate")
    if candidate_version is None:
        import pycaret.classification as pc

        model = pc.load_model(str(CANDIDATE_MODEL.with_suffix("")))
        candidate_version_number = _log_version(
            client, MODEL_NAME, model, candidate_metrics,
            {"algorithm": "GaussianNB", "source": "PyCaret"}, "model", "candidate",
        )
        print(f"кандидат зарегистрирован: версия {candidate_version_number}, F1 {candidate_metrics['f1']}")
    else:
        candidate_version_number = candidate_version.version
        print(f"кандидат уже зарегистрирован: версия {candidate_version_number}")

    # 3. Проверка качества и перевод в Staging
    baseline_f1 = float(baseline_metrics["f1"])
    candidate_f1 = float(candidate_metrics["f1"])
    passed = candidate_f1 >= baseline_f1 * STAGING_TOLERANCE
    if passed:
        client.transition_model_version_stage(
            name=MODEL_NAME, version=str(candidate_version_number), stage="Staging",
            archive_existing_versions=False,
        )
        print(f"кандидат переведен в Staging: F1 {candidate_f1} против {baseline_f1} у Production")
    else:
        print(f"кандидат не прошел проверку: F1 {candidate_f1} ниже {baseline_f1 * STAGING_TOLERANCE:.4f}")

    state = {
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_name": MODEL_NAME,
        "staging_tolerance": STAGING_TOLERANCE,
        "baseline": {"version": str(version), "metrics": baseline_metrics},
        "candidate": {"version": str(candidate_version_number), "metrics": candidate_metrics,
                      "passed_gate": bool(passed)},
        "versions": [
            {
                "version": v.version,
                "stage": v.current_stage,
                "role": v.tags.get("role"),
                "f1": v.tags.get("metrics_f1"),
                "run_id": v.run_id,
            }
            for v in client.search_model_versions(f"name='{MODEL_NAME}'")
        ],
    }
    with open(ARTIFACTS_DIR / "registry_state.json", "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)

    print("состояние реестра: artifacts/registry_state.json")
    for item in sorted(state["versions"], key=lambda x: int(x["version"])):
        print(f"  версия {item['version']}: {item['stage']:10} роль={item['role']} F1={item['f1']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
