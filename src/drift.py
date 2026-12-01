"""Мониторинг дрифта: PSI как основная метрика, KS-тест и хи-квадрат как проверка.

Логика:
  для каждого признака считается PSI между reference и current;
  для числовых дополнительно KS-тест, для категориальных хи-квадрат;
  решение о переобучении принимается по максимальному PSI и по порогу из .env.

Запуск:
    python -m src.drift

Результаты:
    artifacts/drift_report.json      машинночитаемый отчет
    artifacts/figures/drift_psi.png  вклад каждого признака в дрифт
    artifacts/figures/drift_distributions.png  распределения топ-3 признаков
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.config import (
    ARTIFACTS_DIR,
    COLORS,
    FIGURES_DIR,
    KS_ALPHA,
    PSI_THRESHOLD,
)

PSI_BINS = 10
EPS = 1e-4


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series)


def psi_numeric(reference: pd.Series, current: pd.Series, bins: int = PSI_BINS) -> float:
    """PSI для числового признака: квантильные корзины по reference."""
    edges = np.unique(np.quantile(reference.dropna(), np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        edges = np.unique(np.linspace(reference.min(), reference.max(), bins + 1))
    edges = np.array(edges, dtype=float)
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_share = np.histogram(reference.dropna(), bins=edges)[0] / max(len(reference), 1)
    cur_share = np.histogram(current.dropna(), bins=edges)[0] / max(len(current), 1)

    ref_share = np.clip(ref_share, EPS, None)
    cur_share = np.clip(cur_share, EPS, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def psi_categorical(reference: pd.Series, current: pd.Series) -> float:
    """PSI для категориального признака: доли категорий."""
    ref_counts = reference.astype(str).value_counts(normalize=True)
    cur_counts = current.astype(str).value_counts(normalize=True)
    categories = sorted(set(ref_counts.index) | set(cur_counts.index))

    ref_share = np.array([ref_counts.get(c, 0.0) for c in categories], dtype=float)
    cur_share = np.array([cur_counts.get(c, 0.0) for c in categories], dtype=float)
    ref_share = np.clip(ref_share, EPS, None)
    cur_share = np.clip(cur_share, EPS, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def psi(reference: pd.Series, current: pd.Series) -> float:
    if _is_numeric(reference) and _is_numeric(current):
        return psi_numeric(reference, current)
    return psi_categorical(reference, current)


def _interpret(value: float) -> str:
    if value < 0.1:
        return "стабильно"
    if value < PSI_THRESHOLD:
        return "умеренный сдвиг"
    return "значительный сдвиг"


def _load_prepared() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Читает подготовленные выборки (метки приведены к good и bad).

    Если файлов нет, запускает подготовку из src.data.
    """
    ref_path = ARTIFACTS_DIR / "reference.csv"
    cur_path = ARTIFACTS_DIR / "current.csv"
    if not ref_path.exists() or not cur_path.exists():
        from src.data import prepare

        prepare()
    reference = pd.read_csv(ref_path)
    current = pd.read_csv(cur_path)
    drop = [c for c in ("target_bin",) if c in reference.columns]
    return reference.drop(columns=drop), current.drop(columns=drop)


def analyse() -> dict:
    reference, current = _load_prepared()
    common = [c for c in reference.columns if c in current.columns]

    features: dict[str, dict] = {}
    for column in common:
        ref_col, cur_col = reference[column], current[column]
        value = psi(ref_col, cur_col)
        row = {
            "type": "numeric" if _is_numeric(ref_col) else "categorical",
            "psi": round(value, 4),
            "drifted": bool(value >= PSI_THRESHOLD),
            "interpretation": _interpret(value),
        }
        if row["type"] == "numeric":
            ks = stats.ks_2samp(ref_col.dropna(), cur_col.dropna())
            row["ks_stat"] = round(float(ks.statistic), 4)
            row["ks_pvalue"] = float(ks.pvalue)
            row["ks_significant"] = bool(ks.pvalue < KS_ALPHA)
        else:
            table = pd.crosstab(ref_col.astype(str), cur_col.astype(str))
            if table.shape[0] > 1 and table.shape[1] > 1:
                chi2, pvalue, _, _ = stats.chi2_contingency(table)
                row["chi2_stat"] = round(float(chi2), 4)
                row["chi2_pvalue"] = float(pvalue)
                row["chi2_significant"] = bool(pvalue < KS_ALPHA)
        features[column] = row

    max_column = max(features, key=lambda c: features[c]["psi"])
    drifted = [c for c, v in features.items() if v["drifted"]]
    decision = features[max_column]["psi"] >= PSI_THRESHOLD

    return {
        "computed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reference_rows": int(len(reference)),
        "current_rows": int(len(current)),
        "psi_threshold": PSI_THRESHOLD,
        "ks_alpha": KS_ALPHA,
        "features": features,
        "drifted_features": drifted,
        "drifted_share": round(len(drifted) / len(features), 4),
        "max_psi_feature": max_column,
        "max_psi": features[max_column]["psi"],
        "needs_retraining": bool(decision),
        "decision_reason": (
            f"PSI признака {max_column} = {features[max_column]['psi']} "
            f"{'превышает' if decision else 'не превышает'} порог {PSI_THRESHOLD}"
        ),
    }


def plot_psi(report: dict) -> None:
    items = sorted(report["features"].items(), key=lambda kv: kv[1]["psi"])
    names = [k for k, _ in items]
    values = [v["psi"] for _, v in items]
    colors = [COLORS["alert"] if meta["drifted"] else COLORS["neutral"] for _, meta in items]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(names, values, color=colors)
    ax.axvline(report["psi_threshold"], color=COLORS["dark"], linestyle="--", linewidth=1,
               label=f"порог PSI = {report['psi_threshold']}")
    ax.set_xlabel("PSI")
    ax.set_title("Вклад признаков в дрифт\n(темно-красный - выше порога, серый - в норме)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "drift_psi.png", bbox_inches="tight", dpi=130)
    plt.close(fig)


def plot_distributions(report: dict, top: int = 3) -> None:
    reference, current = _load_prepared()
    columns = sorted(report["features"], key=lambda c: report["features"][c]["psi"], reverse=True)[:top]

    fig, axes = plt.subplots(1, len(columns), figsize=(5 * len(columns), 3.6))
    if len(columns) == 1:
        axes = [axes]

    for ax, column in zip(axes, columns):
        ref_col, cur_col = reference[column], current[column]
        if _is_numeric(ref_col):
            ax.hist(ref_col, bins=20, alpha=0.65, label="reference", color=COLORS["primary"])
            ax.hist(cur_col, bins=20, alpha=0.65, label="current", color=COLORS["secondary"])
        else:
            ref_share = ref_col.astype(str).value_counts(normalize=True).sort_index()
            cur_share = cur_col.astype(str).value_counts(normalize=True).sort_index()
            idx = np.arange(len(ref_share))
            ax.bar(idx - 0.2, ref_share.values, width=0.4, label="reference", color=COLORS["primary"])
            ax.bar(idx + 0.2, cur_share.reindex(ref_share.index).fillna(0).values, width=0.4,
                   label="current", color=COLORS["secondary"])
            ax.set_xticks(idx)
            ax.set_xticklabels(ref_share.index, rotation=45, ha="right", fontsize=7)
        psi_value = report["features"][column]["psi"]
        ax.set_title(f"{column}\nPSI = {psi_value}")
        ax.legend(fontsize=8)

    fig.suptitle("Распределения признаков с наибольшим дрифтом", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "drift_distributions.png", bbox_inches="tight", dpi=130)
    plt.close(fig)


def main() -> int:
    report = analyse()
    with open(ARTIFACTS_DIR / "drift_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    plot_psi(report)
    plot_distributions(report)

    print(f"признаков проверено: {len(report['features'])}")
    print(f"выше порога PSI: {len(report['drifted_features'])} ({report['drifted_share']:.0%})")
    print(f"максимальный PSI: {report['max_psi']} у признака {report['max_psi_feature']}")
    print(f"решение: {'переобучение требуется' if report['needs_retraining'] else 'переобучение не требуется'}")
    print(f"основание: {report['decision_reason']}")
    print("файлы: artifacts/drift_report.json, artifacts/figures/drift_psi.png, "
          "artifacts/figures/drift_distributions.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
