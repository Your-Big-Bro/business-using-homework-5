"""Этап 3: автоматический подбор модели через PyCaret с логированием в MLflow.

Переобучение идет на всех доступных данных: исторические 1000 строк и свежие
228 строк с дрифтом. Только новые строки использовать нельзя: в них 18 дефолтов,
этого мало для устойчивой кросс-валидации.

Запуск:
    python -m src.train_pycaret

Результаты:
    models/best_model_pycaret.pkl      лучшая модель (формат PyCaret)
    artifacts/pycaret_results.json     лидерборд и метрики на отложенной выборке
    artifacts/figures/pycaret_compare.png  сравнение моделей по F1
    mlruns/, mlflow.db                 эксперименты MLflow
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import setuptools  # noqa: F401  # подключает distutils для PyCaret на Python 3.12
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.config import (
    ARTIFACTS_DIR,
    COLORS,
    FIGURES_DIR,
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_URI,
    MODELS_DIR,
    POSITIVE_LABEL,
    RANDOM_STATE,
    TARGET,
)

MODEL_BASENAME = "best_model_pycaret"


def _metrics(y_true, y_pred, y_proba) -> dict:
    """Метрики для положительного класса 1, то есть bad."""
    return {
        "rows": int(len(y_true)),
        "positive_share": round(float(pd.Series(y_true).mean()), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
    }


def _plot_leaderboard(leaderboard: pd.DataFrame) -> None:
    data = leaderboard.sort_values("F1")
    colors = [COLORS["primary"] if i == len(data) - 1 else COLORS["neutral"] for i in range(len(data))]

    fig, ax = plt.subplots(figsize=(9, max(4, 0.4 * len(data))))
    ax.barh(data["model"], data["F1"], color=colors)
    ax.set_xlabel("F1 на кросс-валидации")
    ax.set_title("Сравнение моделей PyCaret\n(фиолетовый - победитель)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "pycaret_compare.png", bbox_inches="tight", dpi=130)
    plt.close(fig)


def main() -> int:
    from pycaret.classification import compare_models, predict_model, save_model, setup

    reference = pd.read_csv(ARTIFACTS_DIR / "reference.csv").drop(columns=["target_bin"])
    current = pd.read_csv(ARTIFACTS_DIR / "current.csv").drop(columns=["target_bin"])
    data = pd.concat([reference, current], ignore_index=True)
    # PyCaret кодирует цель по алфавиту, поэтому заранее приводим ее к числам:
    # 1 - bad (дефолт), 0 - good. Иначе положительным классом станет good.
    data[TARGET] = (data[TARGET] == POSITIVE_LABEL).astype(int)

    train_df, test_df = train_test_split(
        data, test_size=0.2, random_state=RANDOM_STATE, stratify=data[TARGET]
    )
    # Отложенную выборку сохраняем: на ней же сравниваем кандидата с текущей моделью
    test_df.to_csv(ARTIFACTS_DIR / "holdout.csv", index=False)
    print(f"данные: всего {len(data)}, train {len(train_df)}, test {len(test_df)}, "
          f"доля bad {data[TARGET].mean():.1%}")

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    run_started_ms = int(time.time() * 1000)

    setup(
        data=train_df,
        target=TARGET,
        session_id=RANDOM_STATE,
        train_size=0.99,  # отложенную выборку держим свою, здесь нужен любой валидный размер
        fold=5,
        log_experiment=True,
        experiment_name=MLFLOW_EXPERIMENT,
        log_plots=True,
        verbose=False,
        html=False,
        n_jobs=1,  # на Windows с кириллическим путем пул joblib падает, считаем последовательно
    )

    best = compare_models(sort="F1", verbose=False)
    if isinstance(best, list):
        best = best[0]
    if best is None:
        raise RuntimeError("PyCaret не выбрал ни одной модели")

    # Лидерборд собираем из MLflow: PyCaret логирует каждый вариант отдельным
    # запуском с метриками и гиперпараметрами. Берем только текущий прогон.
    runs = mlflow.search_runs(
        experiment_names=[MLFLOW_EXPERIMENT],
        filter_string=f"attributes.start_time >= {run_started_ms}",
    )
    f1_col = next((c for c in runs.columns if c.lower() == "metrics.f1"), None)
    if f1_col is None:
        raise RuntimeError("в MLflow нет метрики F1: проверьте log_experiment в setup")
    leaderboard = runs.dropna(subset=[f1_col]).copy()
    leaderboard["model"] = leaderboard.get("tags.mlflow.runName", "unknown")
    leaderboard = leaderboard.rename(columns={f1_col: "F1"})
    leaderboard = leaderboard.sort_values("F1", ascending=False).reset_index(drop=True)

    # predict_model сам применяет препроцессинг PyCaret. raw_score=True отдает
    # вероятности по классам, иначе легко перепутать P(bad) и P(good).
    preds = predict_model(best, data=test_df, raw_score=True)
    label_col = "prediction_label" if "prediction_label" in preds.columns else "Label"
    if "prediction_score_1" in preds.columns:
        proba = preds["prediction_score_1"]
    else:
        score_cols = sorted(c for c in preds.columns if "score" in c.lower())
        if not score_cols:
            raise RuntimeError(f"в predict_model нет вероятностей: {list(preds.columns)}")
        proba = preds[score_cols[-1]]
    metrics = _metrics(test_df[TARGET].to_numpy(), preds[label_col].to_numpy(), proba.to_numpy())

    model_path = MODELS_DIR / MODEL_BASENAME
    save_model(best, str(model_path))
    saved = model_path.with_suffix(".pkl")
    if not saved.exists() and model_path.exists():
        saved = model_path

    _plot_leaderboard(leaderboard[["model", "F1"]])

    result = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_positive_share": round(float(train_df[TARGET].mean()), 4),
        "best_model": type(best).__name__,
        "best_model_params": {k: str(v) for k, v in best.get_params().items()},
        "models_compared": int(len(leaderboard)),
        "cv_leaderboard": leaderboard.head(15)[["model", "F1"]].to_dict(orient="records"),
        "holdout_metrics": metrics,
        "model_path": str(saved.relative_to(MODELS_DIR.parent)),
        "mlflow_tracking_uri": MLFLOW_TRACKING_URI,
        "mlflow_experiment": MLFLOW_EXPERIMENT,
    }
    with open(ARTIFACTS_DIR / "pycaret_results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)

    print(f"лучшая модель: {type(best).__name__}, F1 на CV {leaderboard.iloc[0]['F1']:.4f}")
    print(f"моделей сравнено: {len(leaderboard)}")
    print("метрики на отложенной выборке:", metrics)
    print("файлы: models/best_model_pycaret.pkl, artifacts/pycaret_results.json, "
          "artifacts/figures/pycaret_compare.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
