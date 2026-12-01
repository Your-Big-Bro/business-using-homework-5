"""Сборка отчета Homework_5_report.docx по артефактам проекта."""
from __future__ import annotations

import json
import os
from datetime import date

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ART = os.path.join(ROOT, "artifacts")
FIG = os.path.join(ART, "figures")
SHOTS = os.path.join(ART, "screenshots")

ACCENT = RGBColor(0x6C, 0x3F, 0xC5)
SECONDARY = RGBColor(0x2E, 0x7D, 0x32)
GREY = RGBColor(0x55, 0x55, 0x55)


def load(name: str) -> dict:
    with open(os.path.join(ART, name), encoding="utf-8") as f:
        return json.load(f)


def caption(doc, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.italic = True
    run.font.size = Pt(9)
    run.font.color.rgb = GREY


def picture(doc, path: str, width_cm: float = 16.0, cap: str | None = None) -> None:
    if not os.path.exists(path):
        doc.add_paragraph(f"[нет файла: {os.path.basename(path)}]")
        return
    doc.add_picture(path, width=Cm(width_cm))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if cap:
        caption(doc, cap)


def table(doc, headers: list[str], rows: list[list[str]], widths: list[float] | None = None,
          size: float = 9.5):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        cell = t.rows[0].cells[i]
        cell.text = ""
        run = cell.paragraphs[0].add_run(h)
        run.bold = True
        run.font.size = Pt(size)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for row in rows:
        cells = t.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(str(value))
            run.font.size = Pt(size)
            cells[i].paragraphs[0].alignment = (
                WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            )
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    doc.add_paragraph()
    return t


def bullet(doc, text: str) -> None:
    p = doc.add_paragraph(text, style="List Bullet")
    p.paragraph_format.space_after = Pt(4)


def heading(doc, text: str, level: int = 1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = ACCENT if level == 1 else SECONDARY
    return h


def build() -> str:
    drift = load("drift_report.json")
    pycaret = load("pycaret_results.json")
    registry = load("registry_state.json")
    ab = load("ab_results.json")

    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    for section in doc.sections:
        section.top_margin = Cm(2)
        section.bottom_margin = Cm(2)
        section.left_margin = Cm(2.2)
        section.right_margin = Cm(1.8)

    # титул
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("Задание 5")
    run.bold = True
    run.font.size = Pt(26)
    run.font.color.rgb = ACCENT

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("ML-процесс от мониторинга до A/B теста")
    run.font.size = Pt(17)
    run.font.color.rgb = ACCENT

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("Курс «Бизнес-применение машинного обучения»")
    run.font.size = Pt(11)
    run.italic = True

    doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("credit-g · PyCaret · MLflow · Airflow · Flask\n" + f"{date.today():%d.%m.%Y}")
    run.font.size = Pt(10.5)

    doc.add_paragraph()
    heading(doc, "Краткое резюме")
    doc.add_paragraph(
        "Построен полный контур переобучения модели кредитного скоринга: проверка дрифта "
        "в Airflow, автоматический подбор модели через PyCaret, регистрация версий в MLflow "
        "со стадиями Staging и Production, A/B тест на Flask-роутере и статистический анализ "
        "результатов. Новая модель не была переведена в Production: тест не показал "
        "значимого улучшения качества."
    )
    table(
        doc,
        ["Показатель", "Значение"],
        [
            ["Максимальный PSI (возраст)", f"{drift['max_psi']} при пороге {drift['psi_threshold']}"],
            ["Признаков с дрифтом", f"{len(drift['drifted_features'])} из {len(drift['features'])}"],
            ["Победитель AutoML", f"{pycaret['best_model']}, F1 {pycaret['holdout_metrics']['f1']}"],
            ["Версий в реестре", f"{len(registry['versions'])}: Production и Staging"],
            ["Заявок в A/B тесте", f"{ab['requests_total']}"],
            ["Вердикт", ab["decision"]],
        ],
        widths=[8.5, 7.0],
    )

    # постановка
    heading(doc, "1. Постановка задачи")
    doc.add_paragraph(
        "Требовалось собрать автоматический цикл: замечать деградацию данных, переобучать "
        "модель без ручных шагов, хранить версии моделей и проверять новую модель на живом "
        "трафике, принимая решение по статистике, а не по интуиции."
    )
    table(
        doc,
        ["Этап", "Что требуется", "Реализация"],
        [
            ["1", "Мониторинг дрифта и запуск retraining", "PSI и KS-тест, Airflow DAG с ветвлением"],
            ["2", "AutoML через PyCaret", "setup, compare_models, save_model, логирование в MLflow"],
            ["3", "Регистрация в MLflow Registry", "версии, стадии Staging и Production, теги метрик"],
            ["4", "A/B тест через Flask", "роутер по хешу user_id, логирование, смена доли трафика"],
            ["5", "Сбор метрик и анализ", "t-тест, хи-квадрат, бизнес-метрики, вердикт"],
        ],
        widths=[1.3, 6.5, 7.7],
    )

    # данные
    heading(doc, "2. Данные")
    doc.add_paragraph(
        "Использован датасет credit-g: 1000 клиентов, 20 признаков, целевая переменная good или bad. "
        "Историческая выборка описывает популяцию, на которой обучалась модель из прошлого задания. "
        "Текущая выборка имитирует новый поток: возраст клиентов увеличен на 5 лет, доля дефолтов "
        "снижена до 7.9 процента."
    )
    summary = load("data_summary.json")
    table(
        doc,
        ["Выборка", "Строк", "Признаков", "Доля bad", "Средний возраст"],
        [
            ["reference", summary["reference"]["rows"], summary["reference"]["columns"],
             f"{summary['reference']['positive_share']:.1%}", summary["reference"]["age_mean"]],
            ["current", summary["current"]["rows"], summary["current"]["columns"],
             f"{summary['current']['positive_share']:.1%}", summary["current"]["age_mean"]],
        ],
        widths=[3.5, 2.5, 3.0, 3.2, 3.5],
    )

    # дрифт
    heading(doc, "3. Мониторинг дрифта")
    doc.add_paragraph(
        "Для каждого признака считается PSI: для числовых по квантильным корзинам, для "
        "категориальных по долям категорий. Дополнительно выполняется KS-тест для числовых "
        "и хи-квадрат для категориальных признаков. Решение о переобучении принимается по "
        "максимальному PSI и порогу 0.2."
    )
    top = sorted(drift["features"].items(), key=lambda kv: kv[1]["psi"], reverse=True)[:6]
    table(
        doc,
        ["Признак", "Тип", "PSI", "Интерпретация"],
        [[name, value["type"], value["psi"], value["interpretation"]] for name, value in top],
        widths=[4.5, 3.0, 2.5, 6.5],
    )
    doc.add_paragraph(
        f"Выше порога оказались {len(drift['drifted_features'])} признака: "
        f"{', '.join(drift['drifted_features'])}. Решение системы: "
        f"{'переобучение требуется' if drift['needs_retraining'] else 'переобучение не требуется'}. "
        f"Основание: {drift['decision_reason']}."
    )
    picture(doc, os.path.join(FIG, "drift_psi.png"), 15.0,
            "Рис. 1. Вклад признаков в дрифт, темно-красным показаны признаки выше порога")
    picture(doc, os.path.join(FIG, "drift_distributions.png"), 16.5,
            "Рис. 2. Распределения признаков с наибольшим дрифтом")

    # автомл
    heading(doc, "4. AutoML через PyCaret")
    doc.add_paragraph(
        "PyCaret получает данные, выполняет препроцессинг, кросс-валидацию по пяти фолдам и "
        "сравнивает 13 алгоритмов по F1. Все запуски автоматически логируются в MLflow "
        "благодаря параметру log_experiment=True в setup. Обучение идет на исторических данных "
        "плюс свежие строки, отложенная выборка держится отдельно и используется для сравнения "
        "моделей."
    )
    board = pycaret["cv_leaderboard"][:6]
    table(
        doc,
        ["Модель", "F1 на кросс-валидации"],
        [[row["model"], row["F1"]] for row in board],
        widths=[9.0, 5.0],
    )
    metrics = pycaret["holdout_metrics"]
    doc.add_paragraph(
        f"Лучшая модель: {pycaret['best_model']}. На отложенной выборке ({metrics['rows']} строк, "
        f"доля дефолтов {metrics['positive_share']:.1%}): accuracy {metrics['accuracy']}, "
        f"precision {metrics['precision']}, recall {metrics['recall']}, F1 {metrics['f1']}, "
        f"ROC AUC {metrics['roc_auc']}."
    )
    picture(doc, os.path.join(FIG, "pycaret_compare.png"), 15.0,
            "Рис. 3. Сравнение моделей PyCaret по F1, победитель выделен фиолетовым")

    # реестр
    heading(doc, "5. Регистрация моделей в MLflow")
    doc.add_paragraph(
        "Текущая модель CatBoost из прошлого задания зарегистрирована как версия 1 со стадией "
        "Production. Кандидат из PyCaret оценен на той же отложенной выборке и переведен в "
        "Staging: его F1 не ниже 95 процентов от текущей модели, этого достаточно для допуска "
        "к A/B тесту. Перевод в Production выполняется только после успешного теста."
    )
    table(
        doc,
        ["Версия", "Роль", "Стадия", "F1 на отложенной выборке"],
        [[v["version"], v["role"], v["stage"], v["f1"]] for v in registry["versions"]],
        widths=[3.0, 4.5, 4.0, 5.5],
    )

    # airflow
    heading(doc, "6. Airflow: оркестрация")
    doc.add_paragraph(
        "DAG credit_retraining_pipeline запускается раз в сутки или вручную. Задачи: проверка "
        "дрифта, ветвление по результату, переобучение через PyCaret и регистрация модели. "
        "Если дрифт ниже порога, выполняется пустая ветка и переобучения не происходит. "
        "Airflow развернут в Docker, образ собран на базе apache-airflow 2.10.5 с зависимостями "
        "проекта, в том числе libgomp1 для CatBoost и LightGBM."
    )
    table(
        doc,
        ["Задача", "Оператор", "Что делает"],
        [
            ["check_drift", "PythonOperator", "считает PSI и KS, пишет drift_report.json"],
            ["decide_retraining", "BranchPythonOperator", "выбирает ветку по needs_retraining"],
            ["retrain", "PythonOperator", "запускает src.train_pycaret"],
            ["register", "PythonOperator", "запускает src.register_model"],
            ["skip", "EmptyOperator", "завершает запуск без переобучения"],
        ],
        widths=[4.0, 5.0, 8.0],
    )
    doc.add_paragraph(
        "Проверочный запуск прошел целиком за 65 секунд: проверка дрифта 2 секунды, "
        "переобучение 50 секунд, регистрация 3 секунды. Ветка skip в этом запуске была "
        "пропущена, так как дрифт превысил порог."
    )
    picture(doc, os.path.join(SHOTS, "airflow_graph.png"), 16.5,
            "Рис. 4. Граф задач успешного запуска DAG в Airflow")

    # A/B
    heading(doc, "7. A/B тест")
    doc.add_paragraph(
        "Flask-роутер распределяет заявки между моделью A (Production) и моделью B (Staging) "
        "по хешу user_id, поэтому один клиент всегда попадает в одну группу. Каждый запрос "
        "логируется: время, идентификатор заявки, группа, версия модели, признаки, "
        "предсказание, вероятность и задержка. Доля трафика меняется на лету через админский "
        "эндпоинт."
    )
    groups = ab["groups"]
    table(
        doc,
        ["Метрика", "A: Production (CatBoost)", "B: Staging (Naive Bayes)"],
        [
            ["Заявок", groups["A"]["requests"], groups["B"]["requests"]],
            ["Accuracy", groups["A"]["accuracy"], groups["B"]["accuracy"]],
            ["Precision", groups["A"]["precision"], groups["B"]["precision"]],
            ["Recall", groups["A"]["recall"], groups["B"]["recall"]],
            ["F1", groups["A"]["f1"], groups["B"]["f1"]],
            ["Доля одобрений", groups["A"]["approval_rate"], groups["B"]["approval_rate"]],
            ["Дефолтов среди одобренных", groups["A"]["bad_approval_rate"], groups["B"]["bad_approval_rate"]],
            ["Задержка p95, мс", groups["A"]["p95_latency_ms"], groups["B"]["p95_latency_ms"]],
        ],
        widths=[6.0, 5.5, 5.5],
    )
    tests = ab["tests"]
    table(
        doc,
        ["Проверка", "Статистика", "p-value", "Вывод"],
        [
            ["Хи-квадрат по правильности ответов", tests["accuracy_chi2"],
             f"{tests['accuracy_pvalue']:.4f}",
             "значимо, B хуже" if tests["accuracy_significant"] else "не значимо"],
            ["Хи-квадрат по доле одобрений", tests["approval_chi2"],
             f"{tests['approval_pvalue']:.4f}",
             "значимо" if tests["approval_significant"] else "не значимо"],
            ["t-тест по предсказанным вероятностям", tests["probability_ttest"],
             f"{tests['probability_pvalue']:.4f}",
             "не значимо" if not tests["probability_significant"] else "значимо"],
        ],
        widths=[7.0, 3.0, 3.0, 5.0],
    )
    picture(doc, os.path.join(FIG, "ab_metrics.png"), 15.0,
            "Рис. 5. Метрики качества моделей A и B на живом трафике")
    picture(doc, os.path.join(FIG, "ab_business.png"), 13.5,
            "Рис. 6. Бизнес-метрики: доля одобрений и доля дефолтов среди одобренных")

    # выводы
    heading(doc, "8. Вердикт и выводы")
    doc.add_paragraph(
        f"Вердикт системы: {ab['decision']}. Модель B остается в Staging, Production не меняется."
    )
    for text in [
        "Модель B лучше ловит дефолты: recall 0.61 против 0.54, F1 выше на 0.015. "
        "Но общая точность значимо ниже: 0.7558 против 0.8004 при p = 0.0191.",
        "Модель B одобряет меньше заявок (69.6 процента против 78.3) и при этом чаще "
        "одобряет дефолтных клиентов (15.6 процента против 14.3). Для бизнеса это "
        "одновременно потеря выручки и рост риска.",
        "Рост F1 не перекрывает эти потери, поэтому автоматический промоушен блокируется. "
        "Система не выкатывает модель только потому, что она обучилась заново.",
        "Контур работает end-to-end: дрифт обнаружен, переобучение выполнено, версия "
        "зарегистрирована, тест проведен, решение принято по статистике.",
        "Следующий шаг для кандидата: расширить обучающую выборку и подобрать гиперпараметры "
        "через tune_model, затем повторить A/B тест на большем трафике.",
    ]:
        bullet(doc, text)

    # ограничения
    heading(doc, "9. Ограничения")
    for text in [
        "Дрифт синтетический: сдвиг возраста и снижение доли дефолтов заданы вручную.",
        "Выборка мала, поэтому качество моделей шумное, а тест опирается на число заявок.",
        "Бизнес-метрики смоделированы: реальной выручки и конверсии в датасете нет.",
        "Стадии MLflow считаются устаревшими, но используются по требованию задания, "
        "поэтому версия библиотеки зафиксирована на 2.17.",
    ]:
        bullet(doc, text)

    # приложение
    heading(doc, "Приложение. Состав проекта")
    table(
        doc,
        ["Файл", "Назначение"],
        [
            ["Homework_5.ipynb", "исполненный ноутбук со всем пайплайном"],
            ["dags/retraining_dag.py", "Airflow DAG"],
            ["docker-compose.yml, docker/", "запуск Airflow в контейнере"],
            ["src/drift.py", "PSI, KS-тест, решение о переобучении"],
            ["src/train_pycaret.py", "AutoML и логирование в MLflow"],
            ["src/register_model.py", "регистрация версий и стадии"],
            ["app.py", "Flask-роутер A/B теста"],
            ["src/ab_analysis.py", "метрики, тесты, вердикт"],
            ["artifacts/", "отчеты, графики, скриншоты, метрики"],
        ],
        widths=[6.5, 10.0],
    )
    doc.add_paragraph(
        "Воспроизведение: установить зависимости в .pylibs, выполнить tools/patch_pycaret.py, "
        "затем python -m src.data, src.drift, src.train_pycaret, src.register_model, "
        "запустить app.py и генератор трафика, выполнить src.ab_analysis. "
        "Airflow поднимается командой docker compose up -d."
    )

    out = os.path.join(ROOT, "Homework_5_report.docx")
    doc.save(out)
    print("saved:", out)
    return out


if __name__ == "__main__":
    build()
