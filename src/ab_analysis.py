"""Анализ A/B теста: метрики качества, бизнес-метрики, статистическая значимость.

Читает логи роутера (logs/ab_requests.csv) и истинные метки
(logs/ab_ground_truth.csv), считает метрики по группам A и B, проверяет
значимость различий и выносит вердикт о переводе модели в Production.

Запуск:
    python -m src.ab_analysis            только анализ
    python -m src.ab_analysis --promote  при победе B перевести версию в Production

Результаты:
    artifacts/ab_results.json
    artifacts/figures/ab_metrics.png
    artifacts/figures/ab_business.png
    artifacts/figures/ab_probabilities.png
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.config import ARTIFACTS_DIR, COLORS, FIGURES_DIR, LOG_PATH, ROOT

GROUND_TRUTH = ROOT / "logs" / "ab_ground_truth.csv"
ALPHA = 0.05


def _load() -> pd.DataFrame:
    if not LOG_PATH.exists() or not GROUND_TRUTH.exists():
        raise FileNotFoundError(
            "нет логов. Сначала поднимите app.py и прогоните tools/generate_traffic.py"
        )
    requests = pd.read_csv(LOG_PATH)
    truth = pd.read_csv(GROUND_TRUTH)
    data = requests.merge(truth[["request_id", "true_label"]], on="request_id", how="inner")
    data["true_label"] = data["true_label"].astype(int)
    data["prediction"] = data["prediction"].astype(int)
    return data


def _group_metrics(data: pd.DataFrame, group: str) -> dict:
    part = data[data["group"] == group]
    y_true = part["true_label"].to_numpy()
    y_pred = part["prediction"].to_numpy()
    approved = y_pred == 0
    bad_clients = y_true == 1
    return {
        "requests": int(len(part)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "approval_rate": round(float(approved.mean()), 4),
        "bad_approval_rate": round(float((approved & bad_clients).sum() / max(approved.sum(), 1)), 4),
        "mean_probability": round(float(part["probability"].mean()), 4),
        "p95_latency_ms": round(float(part["latency_ms"].quantile(0.95)), 2),
        "true_bad_share": round(float(bad_clients.mean()), 4),
    }


def _tests(data: pd.DataFrame, metrics: dict) -> dict:
    a = data[data["group"] == "A"]
    b = data[data["group"] == "B"]

    correct_a = int((a["prediction"] == a["true_label"]).sum())
    wrong_a = int((a["prediction"] != a["true_label"]).sum())
    correct_b = int((b["prediction"] == b["true_label"]).sum())
    wrong_b = int((b["prediction"] != b["true_label"]).sum())
    chi2_acc, p_acc = stats.chi2_contingency([[correct_a, wrong_a], [correct_b, wrong_b]])[:2]

    approved_a = int((a["prediction"] == 0).sum())
    declined_a = int((a["prediction"] != 0).sum())
    approved_b = int((b["prediction"] == 0).sum())
    declined_b = int((b["prediction"] != 0).sum())
    chi2_appr, p_appr = stats.chi2_contingency([[approved_a, declined_a], [approved_b, declined_b]])[:2]

    t_prob, p_prob = stats.ttest_ind(a["probability"], b["probability"], equal_var=False)
    t_lat, p_lat = stats.ttest_ind(a["latency_ms"], b["latency_ms"], equal_var=False)

    return {
        "accuracy_chi2": round(float(chi2_acc), 4),
        "accuracy_pvalue": float(p_acc),
        "accuracy_significant": bool(p_acc < ALPHA),
        "approval_chi2": round(float(chi2_appr), 4),
        "approval_pvalue": float(p_appr),
        "approval_significant": bool(p_appr < ALPHA),
        "probability_ttest": round(float(t_prob), 4),
        "probability_pvalue": float(p_prob),
        "probability_significant": bool(p_prob < ALPHA),
        "latency_ttest": round(float(t_lat), 4),
        "latency_pvalue": float(p_lat),
        "latency_significant": bool(p_lat < ALPHA),
        "alpha": ALPHA,
    }


def _plot_metrics(metrics: dict) -> None:
    names = ["accuracy", "precision", "recall", "f1"]
    labels = ["Accuracy", "Precision", "Recall", "F1"]
    a_vals = [metrics["A"][k] for k in names]
    b_vals = [metrics["B"][k] for k in names]

    x = range(len(names))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar([i - 0.2 for i in x], a_vals, width=0.4, label="A: Production (CatBoost)", color=COLORS["primary"])
    ax.bar([i + 0.2 for i in x], b_vals, width=0.4, label="B: Staging (Naive Bayes)", color=COLORS["secondary"])
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.set_title("Метрики качества моделей A и B на живом трафике")
    ax.legend(loc="lower right", fontsize=8)
    for i, (va, vb) in enumerate(zip(a_vals, b_vals)):
        ax.text(i - 0.2, va + 0.02, f"{va:.2f}", ha="center", fontsize=8)
        ax.text(i + 0.2, vb + 0.02, f"{vb:.2f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "ab_metrics.png", bbox_inches="tight", dpi=130)
    plt.close(fig)


def _plot_business(metrics: dict) -> None:
    names = ["approval_rate", "bad_approval_rate"]
    labels = ["Доля одобрений", "Доля дефолтов среди одобренных"]
    a_vals = [metrics["A"][k] for k in names]
    b_vals = [metrics["B"][k] for k in names]

    x = range(len(names))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([i - 0.2 for i in x], a_vals, width=0.4, label="A: Production", color=COLORS["primary"])
    ax.bar([i + 0.2 for i in x], b_vals, width=0.4, label="B: Staging", color=COLORS["secondary"])
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_title("Бизнес-метрики A/B теста")
    ax.legend(fontsize=8)
    for i, (va, vb) in enumerate(zip(a_vals, b_vals)):
        ax.text(i - 0.2, va + 0.01, f"{va:.3f}", ha="center", fontsize=8)
        ax.text(i + 0.2, vb + 0.01, f"{vb:.3f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "ab_business.png", bbox_inches="tight", dpi=130)
    plt.close(fig)


def _plot_probabilities(data: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for group, color in (("A", COLORS["primary"]), ("B", COLORS["secondary"])):
        part = data[data["group"] == group]
        ax.hist(part["probability"], bins=25, alpha=0.6, label=f"модель {group}", color=color)
    ax.set_xlabel("Предсказанная вероятность дефолта")
    ax.set_ylabel("Число заявок")
    ax.set_title("Распределение вероятностей по группам")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "ab_probabilities.png", bbox_inches="tight", dpi=130)
    plt.close(fig)


def analyze(promote: bool = False) -> dict:
    """Считает метрики и тесты, сохраняет артефакты, возвращает результат."""
    data = _load()
    metrics = {group: _group_metrics(data, group) for group in ("A", "B")}
    tests = _tests(data, metrics)

    f1_gain = metrics["B"]["f1"] - metrics["A"]["f1"]
    accuracy_loss = metrics["B"]["accuracy"] < metrics["A"]["accuracy"] and tests["accuracy_significant"]
    risk_worse = metrics["B"]["bad_approval_rate"] > metrics["A"]["bad_approval_rate"]

    if accuracy_loss:
        decision = "оставить A: у модели B значимо ниже accuracy"
    elif f1_gain > 0 and not risk_worse:
        decision = "перевести B в Production"
    elif f1_gain <= 0:
        decision = "оставить A: F1 у модели B не выше"
    else:
        decision = "оставить A: рост F1 не перекрывает рост доли плохих одобрений"

    _plot_metrics(metrics)
    _plot_business(metrics)
    _plot_probabilities(data)

    result = {
        "analyzed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "requests_total": int(len(data)),
        "groups": metrics,
        "tests": tests,
        "f1_delta_b_minus_a": round(float(f1_gain), 4),
        "accuracy_significantly_worse": bool(accuracy_loss),
        "bad_approval_rate_worse": bool(risk_worse),
        "decision": decision,
        "promoted": False,
    }

    if promote and decision.startswith("перевести"):
        from src.register_model import promote_to_production

        promote_to_production("2")
        result["promoted"] = True

    with open(ARTIFACTS_DIR / "ab_results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--promote", action="store_true", help="перевести победителя в Production")
    args = parser.parse_args()

    result = analyze(promote=args.promote)
    metrics = result["groups"]
    tests = result["tests"]

    print(f"заявок в анализе: {result['requests_total']}")
    for group in ("A", "B"):
        m = metrics[group]
        print(f"  {group}: n={m['requests']}, accuracy={m['accuracy']}, f1={m['f1']}, "
              f"одобрений={m['approval_rate']:.3f}, дефолтов среди одобренных={m['bad_approval_rate']:.3f}")
    print(f"разница F1 (B - A): {result['f1_delta_b_minus_a']:+.4f}")
    print(f"хи-квадрат по правильности: p = {tests['accuracy_pvalue']:.4f}")
    print(f"хи-квадрат по одобрениям:   p = {tests['approval_pvalue']:.4f}")
    print(f"t-тест по вероятностям:     p = {tests['probability_pvalue']:.4f}")
    print(f"вердикт: {result['decision']}")
    print("файлы: artifacts/ab_results.json, artifacts/figures/ab_*.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())