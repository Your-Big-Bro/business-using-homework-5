"""Подготовка данных для переобучения и A/B теста.

Задача этапа: получить две согласованные выборки из одного датасета credit-g.

  reference  - данные, на которых модель работала до сих пор (1000 строк);
  current    - текущий поток с дрифтом (228 строк: возраст +5 лет,
               доля дефолтов снижена с 30 до 7.9 процента).

Скрипт проверяет совместимость схем, добавляет бинарную целевую переменную
и складывает результат в artifacts/. Запуск:
    python -m src.data
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    CURRENT_PATH,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    REFERENCE_PATH,
    TARGET,
)

BINARY_TARGET = "target_bin"


def _load(path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"нет файла с данными: {path}")
    return pd.read_csv(path)


def _check_schema(reference: pd.DataFrame, current: pd.DataFrame) -> list[str]:
    """Приводит current к схеме reference. Возвращает список отброшенных колонок."""
    ref_cols = list(reference.columns)
    dropped = [c for c in current.columns if c not in ref_cols]
    missing = [c for c in ref_cols if c not in current.columns]
    if missing:
        raise ValueError(f"в текущих данных нет колонок: {missing}")
    if reference.isna().any().any() or current.isna().any().any():
        raise ValueError("в данных есть пропуски, нужна обработка")
    return dropped


def _normalize_target(df: pd.DataFrame) -> pd.DataFrame:
    """Приводит целевую переменную к строковым меткам good и bad.

    Дрифтованный срез из прошлого задания сохранен с бинарной целью 0 и 1,
    исходный датасет содержит строки good и bad.
    """
    out = df.copy()
    if pd.api.types.is_numeric_dtype(out[TARGET]):
        out[TARGET] = out[TARGET].map({1: POSITIVE_LABEL, 0: NEGATIVE_LABEL})
    return out


def _with_binary_target(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out[BINARY_TARGET] = (out[TARGET] == POSITIVE_LABEL).astype(int)
    return out


def prepare() -> dict:
    reference = _load(REFERENCE_PATH)
    current = _load(CURRENT_PATH)
    dropped = _check_schema(reference, current)
    if dropped:
        current = current.drop(columns=dropped)

    reference = _with_binary_target(_normalize_target(reference))
    current = _with_binary_target(_normalize_target(current))

    reference.to_csv(ARTIFACTS_DIR / "reference.csv", index=False)
    current.to_csv(ARTIFACTS_DIR / "current.csv", index=False)

    summary = {
        "prepared_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reference": {
            "rows": int(len(reference)),
            "columns": int(reference.shape[1] - 1),
            "positive_share": round(float(reference[BINARY_TARGET].mean()), 4),
            "age_mean": round(float(reference["age"].mean()), 2),
            "age_median": float(reference["age"].median()),
        },
        "current": {
            "rows": int(len(current)),
            "columns": int(current.shape[1] - 1),
            "positive_share": round(float(current[BINARY_TARGET].mean()), 4),
            "age_mean": round(float(current["age"].mean()), 2),
            "age_median": float(current["age"].median()),
        },
        "target_labels": sorted(reference[TARGET].unique().tolist()),
        "dropped_from_current": dropped,
        "source_files": {
            "reference": str(REFERENCE_PATH.relative_to(REFERENCE_PATH.parents[1])),
            "current": str(CURRENT_PATH.relative_to(CURRENT_PATH.parents[1])),
        },
    }
    with open(ARTIFACTS_DIR / "data_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def main() -> int:
    summary = prepare()
    print("reference:", summary["reference"])
    print("current  :", summary["current"])
    print("файлы    : artifacts/reference.csv, artifacts/current.csv, artifacts/data_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
