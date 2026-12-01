"""Flask-роутер A/B теста между текущей моделью (Production) и кандидатом (Staging).

Роутинг:
  user_id хешируется, доля трафика на модель B задается параметром TRAFFIC_SPLIT_B
  и может меняться на лету через POST /admin/traffic.

Логирование:
  каждый запрос пишется в logs/ab_requests.csv: время, user_id, группа, версия
  модели, входные признаки, предсказание, вероятность, задержка.

Эндпоинты:
  GET  /health         состояние сервиса и загруженных моделей
  POST /predict        предсказание, тело: {"user_id": 42, "features": {...}}
  GET  /admin/state    текущая доля трафика и счетчики по группам
  POST /admin/traffic  изменить долю: {"share_b": 0.7}

Запуск:
    python app.py
"""
from __future__ import annotations

import setuptools  # noqa: F401  # distutils для распаковки пайплайна PyCaret на Python 3.12
import csv
import hashlib
import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import mlflow.catboost
import mlflow.sklearn
import pandas as pd
from flask import Flask, jsonify, request
from mlflow.tracking import MlflowClient

from src.config import (
    ARTIFACTS_DIR,
    FLASK_HOST,
    FLASK_PORT,
    LOG_PATH,
    MLFLOW_TRACKING_URI,
    MODEL_NAME,
    ROUTING_RULE,
    TARGET,
    TRAFFIC_SPLIT_B,
)

ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "demo-token")
LOG_FIELDS = [
    "timestamp", "request_id", "user_id", "group", "model_stage", "model_version",
    "features", "prediction", "probability", "latency_ms",
]

app = Flask(__name__)
_lock = threading.Lock()
_state = {"share_b": float(TRAFFIC_SPLIT_B), "counts": {"A": 0, "B": 0}}
_models: dict[str, dict] = {}

# Порядок признаков фиксируем по обучающей выборке: модели чувствительны к нему
FEATURES = [
    c for c in pd.read_csv(ARTIFACTS_DIR / "reference.csv").columns
    if c not in (TARGET, "target_bin")
]


def _load_models() -> dict[str, dict]:
    """Поднимает версии Production и Staging из MLflow Registry."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    loaded: dict[str, dict] = {}

    for stage, flavor in (("Production", "catboost"), ("Staging", "sklearn")):
        versions = client.get_latest_versions(MODEL_NAME, stages=[stage])
        if not versions:
            raise RuntimeError(f"в реестре нет версии со стадией {stage}")
        version = versions[0]
        uri = f"models:/{MODEL_NAME}/{version.version}"
        if flavor == "catboost":
            model = mlflow.catboost.load_model(uri)
        else:
            model = mlflow.sklearn.load_model(uri)
        loaded[stage] = {"model": model, "version": version.version, "flavor": flavor}
        print(f"загружена модель {stage}: версия {version.version}")
    return loaded


def _route(user_id) -> str:
    """Определяет группу A или B."""
    share = _state["share_b"]
    if share <= 0:
        return "A"
    if share >= 1:
        return "B"
    if ROUTING_RULE == "random" or user_id is None:
        value = int(time.time_ns() % 1000) / 1000
    else:
        digest = hashlib.md5(str(user_id).encode("utf-8")).hexdigest()
        # берем все 128 бит хеша: остаток по модулю 1000 давал заметный перекос на малых id
        value = int(digest, 16) / (16 ** 32)
    return "B" if value < share else "A"


def _predict(stage: str, features: dict) -> tuple[int, float]:
    entry = _models[stage]
    frame = pd.DataFrame([features]).reindex(columns=FEATURES)
    model = entry["model"]
    if entry["flavor"] == "catboost":
        label = int(model.predict(frame).ravel()[0])
        proba = float(model.predict_proba(frame)[0, 1])
    else:
        label = int(model.predict(frame)[0])
        classes = list(getattr(model, "classes_", [0, 1]))
        proba = float(model.predict_proba(frame)[0, classes.index(1)])
    return label, proba


def _log_row(row: dict) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    is_new = not LOG_PATH.exists()
    with _lock, open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


@app.get("/health")
def health():
    return jsonify({
        "status": "ok",
        "models": {stage: {"version": entry["version"], "flavor": entry["flavor"]}
                   for stage, entry in _models.items()},
        "share_b": _state["share_b"],
        "routing_rule": ROUTING_RULE,
    })


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    features = payload.get("features") or {k: v for k, v in payload.items() if k not in ("user_id", "id")}
    if not features:
        return jsonify({"error": "нужен объект features с признаками клиента"}), 400

    user_id = payload.get("user_id", payload.get("id"))
    request_id = payload.get("request_id", "")
    group = _route(user_id)
    stage = "Production" if group == "A" else "Staging"

    started = time.perf_counter()
    try:
        label, proba = _predict(stage, features)
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"модель не смогла сделать предсказание: {exc}"}), 500
    latency_ms = round((time.perf_counter() - started) * 1000, 2)

    with _lock:
        _state["counts"][group] += 1

    _log_row({
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "request_id": request_id,
        "user_id": user_id if user_id is not None else "",
        "group": group,
        "model_stage": stage,
        "model_version": _models[stage]["version"],
        "features": json.dumps(features, ensure_ascii=False),
        "prediction": label,
        "probability": round(proba, 4),
        "latency_ms": latency_ms,
    })

    return jsonify({
        "request_id": request_id,
        "group": group,
        "model_stage": stage,
        "model_version": _models[stage]["version"],
        "prediction": label,
        "prediction_label": "bad" if label == 1 else "good",
        "probability_bad": round(proba, 4),
        "latency_ms": latency_ms,
    })


@app.get("/admin/state")
def admin_state():
    return jsonify({
        "share_b": _state["share_b"],
        "counts": _state["counts"],
        "models": {stage: entry["version"] for stage, entry in _models.items()},
        "log_path": str(LOG_PATH.relative_to(LOG_PATH.parents[1])),
    })


@app.post("/admin/traffic")
def admin_traffic():
    if request.headers.get("X-Admin-Token") != ADMIN_TOKEN:
        return jsonify({"error": "нужен заголовок X-Admin-Token"}), 403
    payload = request.get_json(silent=True) or {}
    share = payload.get("share_b")
    if share is None or not (0 <= float(share) <= 1):
        return jsonify({"error": "share_b должен быть числом от 0 до 1"}), 400
    with _lock:
        _state["share_b"] = float(share)
    return jsonify({"share_b": _state["share_b"]})


def main() -> None:
    print("загрузка моделей из MLflow Registry...")
    _models.update(_load_models())
    print(f"доля трафика на модель B: {_state['share_b']:.0%}, правило: {ROUTING_RULE}")
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=False)


if __name__ == "__main__":
    main()
