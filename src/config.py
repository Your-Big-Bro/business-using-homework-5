"""Конфигурация проекта: пути, параметры эксперимента, палитра графиков.

Все изменяемые параметры читаются из .env (см. .env.example).
Палитра намеренно без синего и желтого цветов.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# --- каталоги ---------------------------------------------------------------
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
MODELS_DIR = ROOT / "models"
LOGS_DIR = ROOT / "logs"
DAGS_DIR = ROOT / "dags"
MLRUNS_DIR = ROOT / "mlruns"
FIGURES_DIR = ARTIFACTS_DIR / "figures"

for _d in (DATA_DIR, ARTIFACTS_DIR, MODELS_DIR, LOGS_DIR, DAGS_DIR, MLRUNS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- данные -----------------------------------------------------------------
RANDOM_STATE = 42
TARGET = "target"
POSITIVE_LABEL = "bad"
NEGATIVE_LABEL = "good"

REFERENCE_PATH = ROOT / os.getenv("REFERENCE_PATH", "data/credit_g.csv")
CURRENT_PATH = ROOT / os.getenv("CURRENT_PATH", "data/credit_g_drifted.csv")

# --- дрифт ------------------------------------------------------------------
PSI_THRESHOLD = float(os.getenv("PSI_THRESHOLD", "0.2"))
KS_ALPHA = float(os.getenv("KS_ALPHA", "0.05"))
# Границы интерпретации PSI, используются только в отчете
PSI_BINS = [(0.0, 0.1, "стабильно"), (0.1, 0.2, "умеренный сдвиг"), (0.2, float("inf"), "значительный сдвиг")]

# --- MLflow -----------------------------------------------------------------
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
MLFLOW_ARTIFACT_ROOT = str(ROOT / os.getenv("MLFLOW_ARTIFACT_ROOT", "mlflow-artifacts"))
MLFLOW_EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "credit-g-retraining")
MODEL_NAME = os.getenv("MODEL_NAME", "credit-g-model")

# --- A/B тест ---------------------------------------------------------------
TRAFFIC_SPLIT_B = float(os.getenv("TRAFFIC_SPLIT_B", "0.5"))
ROUTING_RULE = os.getenv("ROUTING_RULE", "hash")
LOG_PATH = ROOT / os.getenv("LOG_PATH", "logs/ab_requests.csv")

# --- Flask ------------------------------------------------------------------
FLASK_HOST = os.getenv("FLASK_HOST", "127.0.0.1")
FLASK_PORT = int(os.getenv("FLASK_PORT", "8000"))

# --- оформление -------------------------------------------------------------
# Без синего и желтого: фиолетовый, зеленый, темно-красный, серый.
COLORS = {
    "primary": "#6C3FC5",
    "secondary": "#2E7D32",
    "alert": "#A33B3B",
    "neutral": "#595959",
    "light": "#E6E6E6",
    "dark": "#1A1A1A",
}
