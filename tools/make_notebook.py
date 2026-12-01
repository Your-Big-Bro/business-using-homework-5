"""Генератор ноутбука Homework_5.ipynb (собирает весь пайплайн ДЗ 5)."""
from __future__ import annotations

import os

import nbformat as nbf
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

MD_TITLE = """# Задание 5. ML-процесс от мониторинга до A/B теста

Итоговая работа по курсу "Бизнес-применение машинного обучения". Ноутбук проходит
весь контур: дрифт данных, автоматическое переобучение через PyCaret, регистрация
модели в MLflow Registry, A/B тест на Flask-роутере и статистический анализ.

**Стек:** Python 3.12, PyCaret 3.3.2, MLflow 2.17.2, Airflow 2.10.5 (Docker), Flask 3.0.3.

**Данные:** credit-g, 1000 клиентов, 20 признаков. Модель A - CatBoost из прошлого
задания, модель B - победитель PyCaret на текущих данных.
"""

CELL_SETUP = '''%matplotlib inline
import json
import sys
from pathlib import Path

ROOT = Path.cwd()
LIB = ROOT / ".pylibs"
if LIB.exists() and str(LIB) not in sys.path:
    sys.path.insert(0, str(LIB))

# PyCaret на Python 3.12 требует distutils, который удален из стандартной библиотеки
import setuptools  # noqa: F401

import pandas as pd
from IPython.display import Image, display

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 30)

ARTIFACTS = ROOT / "artifacts"
FIGURES = ARTIFACTS / "figures"

print("проект:", ROOT.name)
print("python:", sys.version.split()[0])
'''

MD_DATA = """## Этап 1. Данные

Две выборки из одного датасета `credit-g`: историческая (reference), на которой
работала текущая модель, и текущая (current) с дрифтом: возраст клиентов вырос на
5 лет, доля дефолтов упала с 30 до 7.9 процента.
"""

CELL_DATA = '''from src.data import prepare

summary = prepare()
rows = []
for name in ("reference", "current"):
    part = summary[name]
    rows.append({
        "выборка": name,
        "строк": part["rows"],
        "признаков": part["columns"],
        "доля bad": f"{part['positive_share']:.1%}",
        "средний возраст": part["age_mean"],
    })
pd.DataFrame(rows)
'''

MD_DRIFT = """## Этап 2. Мониторинг дрифта

PSI по каждому признаку (квантильные корзины для числовых, доли категорий для
категориальных), KS-тест и хи-квадрат как подтверждение. Решение о переобучении
принимается по максимальному PSI и порогу 0.2.
"""

CELL_DRIFT = '''from src.drift import analyse as drift_analyse

drift = drift_analyse()
drift_table = pd.DataFrame([
    {
        "признак": name,
        "тип": value["type"],
        "PSI": value["psi"],
        "интерпретация": value["interpretation"],
        "p-value теста": round(value.get("ks_pvalue", value.get("chi2_pvalue", 0)) or 0, 6),
    }
    for name, value in drift["features"].items()
]).sort_values("PSI", ascending=False)

print(f"максимальный PSI: {drift['max_psi']} у признака {drift['max_psi_feature']}")
print(f"признаков выше порога: {len(drift['drifted_features'])} из {len(drift['features'])}")
print(f"решение: {'переобучение требуется' if drift['needs_retraining'] else 'переобучение не требуется'}")
drift_table.head(6)
'''

CELL_DRIFT_FIG = '''display(Image(filename=str(FIGURES / "drift_psi.png"), width=760))
display(Image(filename=str(FIGURES / "drift_distributions.png"), width=900))
'''

MD_AUTOML = """## Этап 3. AutoML через PyCaret

`setup(log_experiment=True)` включает автоматическое логирование в MLflow,
`compare_models` перебирает алгоритмы и выбирает лучший по F1. Обучение идет на
исторических данных плюс свежие строки, отложенная выборка держится отдельно.
"""

CELL_AUTOML = '''from src.train_pycaret import main as train_main

train_main()

pycaret_result = json.loads((ARTIFACTS / "pycaret_results.json").read_text(encoding="utf-8"))
print("лучшая модель:", pycaret_result["best_model"])
print("сравнено моделей:", pycaret_result["models_compared"])
print("метрики на отложенной выборке:", pycaret_result["holdout_metrics"])
pd.DataFrame(pycaret_result["cv_leaderboard"]).head(8)
'''

CELL_AUTOML_FIG = '''display(Image(filename=str(FIGURES / "pycaret_compare.png"), width=760))
'''

MD_REGISTRY = """## Этап 4. Регистрация в MLflow Registry

Текущая модель (CatBoost из ДЗ 4) регистрируется как версия со стадией Production.
Кандидат из PyCaret проверяется на той же отложенной выборке и при прохождении
порога переводится в Staging. Финальное решение о Production принимает A/B тест.
"""

CELL_REGISTRY = '''from src.register_model import main as register_main

register_main()

import mlflow
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
client = MlflowClient(tracking_uri=f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
registered = client.get_registered_model("credit-g-model")
pd.DataFrame([
    {
        "версия": version.version,
        "стадия": version.current_stage,
        "роль": version.tags.get("role"),
        "F1": version.tags.get("metrics_f1"),
    }
    for version in registered.latest_versions
]).sort_values("версия")
'''

MD_AIRFLOW = """## Этап 5. Airflow DAG

DAG `credit_retraining_pipeline` связывает все этапы и запускается раз в сутки или
по требованию. Ветвление идет по результату проверки дрифта: ниже порога - ветка
`skip`, выше - переобучение и регистрация.

DAG выполнен в Docker, ниже - его код и скриншот успешного запуска.
"""

CELL_AIRFLOW_CODE = '''dag_source = (ROOT / "dags" / "retraining_dag.py").read_text(encoding="utf-8")
print(dag_source[:1800])
'''

CELL_AIRFLOW_SHOT = '''shot = ROOT / "artifacts" / "screenshots" / "airflow_graph.png"
if shot.exists():
    display(Image(filename=str(shot), width=900))
else:
    print("скриншот не найден:", shot)
'''

MD_AB = """## Этап 6. A/B тест и его анализ

Flask-роутер делит трафик по хешу `user_id`, логирует каждую заявку и позволяет
менять долю трафика на лету. Ниже - результаты прогона на 2000 заявках и
статистическая проверка различий.
"""

CELL_AB = '''from src.ab_analysis import analyze

ab = analyze(promote=False)
ab_table = pd.DataFrame([
    {
        "группа": group,
        "модель": "A: Production" if group == "A" else "B: Staging",
        "заявок": metrics["requests"],
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "доля одобрений": metrics["approval_rate"],
        "дефолтов среди одобренных": metrics["bad_approval_rate"],
    }
    for group, metrics in ab["groups"].items()
])
tests = ab["tests"]
print(f"хи-квадрат по правильности: p = {tests['accuracy_pvalue']:.4f} "
      f"({'значимо' if tests['accuracy_significant'] else 'не значимо'})")
print(f"хи-квадрат по одобрениям:   p = {tests['approval_pvalue']:.4f}")
print(f"t-тест по вероятностям:     p = {tests['probability_pvalue']:.4f}")
print(f"вердикт: {ab['decision']}")
ab_table
'''

CELL_AB_FIG = '''display(Image(filename=str(FIGURES / "ab_metrics.png"), width=760))
display(Image(filename=str(FIGURES / "ab_business.png"), width=700))
'''

MD_FINAL = """## Итоги

Что показал прогон:

- дрифт есть: PSI по возрасту 0.82 при пороге 0.2, по целевой переменной 0.36;
- контур отреагировал: DAG выполнил переобучение и обновил реестр без ручных шагов;
- AutoML выбрал Naive Bayes с F1 0.5694 на отложенной выборке;
- A/B тест на 2000 заявках показал, что кандидат значимо проигрывает по accuracy,
  поэтому Production не меняется, версия остается в Staging.

Главный вывод: автоматика не должна выкатывать модель только потому, что она
обучилась заново. Промоушен возможен лишь при статистически значимом улучшении,
и здесь этого улучшения нет.

Артефакты этапов лежат в `artifacts/`: отчет по дрифту, лидерборд PyCaret, состояние
реестра, результаты A/B и графики для отчета.
"""


def build() -> str:
    nb = new_notebook()
    nb["cells"] = [
        new_markdown_cell(MD_TITLE),
        new_code_cell(CELL_SETUP),
        new_markdown_cell(MD_DATA),
        new_code_cell(CELL_DATA),
        new_markdown_cell(MD_DRIFT),
        new_code_cell(CELL_DRIFT),
        new_code_cell(CELL_DRIFT_FIG),
        new_markdown_cell(MD_AUTOML),
        new_code_cell(CELL_AUTOML),
        new_code_cell(CELL_AUTOML_FIG),
        new_markdown_cell(MD_REGISTRY),
        new_code_cell(CELL_REGISTRY),
        new_markdown_cell(MD_AIRFLOW),
        new_code_cell(CELL_AIRFLOW_CODE),
        new_code_cell(CELL_AIRFLOW_SHOT),
        new_markdown_cell(MD_AB),
        new_code_cell(CELL_AB),
        new_code_cell(CELL_AB_FIG),
        new_markdown_cell(MD_FINAL),
    ]
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3 (ДЗ 5)", "language": "python", "name": "dz5"},
        "language_info": {"name": "python", "version": "3.12.14"},
    }
    out = os.path.join(ROOT, "Homework_5.ipynb")
    with open(out, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print("written:", out)
    return out


if __name__ == "__main__":
    build()
