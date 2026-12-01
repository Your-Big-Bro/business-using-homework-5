"""Сборка презентации Homework_5_presentation.docx (16:9, по слайду на страницу)."""
from __future__ import annotations

import json
import os
from datetime import date

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ART = os.path.join(ROOT, "artifacts")
FIG = os.path.join(ART, "figures")
SHOTS = os.path.join(ART, "screenshots")

ACCENT = "6C3FC5"
SECONDARY = "2E7D32"
ACCENT_RGB = RGBColor(0x6C, 0x3F, 0xC5)
SECONDARY_RGB = RGBColor(0x2E, 0x7D, 0x32)
GREY = RGBColor(0x59, 0x59, 0x59)
ALERT_RGB = RGBColor(0xA3, 0x3B, 0x3B)

SLIDE_W = 33.87
SLIDE_H = 19.05
CONTENT_W = SLIDE_W - 3.2


def load(name: str) -> dict:
    with open(os.path.join(ART, name), encoding="utf-8") as f:
        return json.load(f)


def shade(cell, color: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), color)
    tc_pr.append(shd)


def accent_bar(doc, color: str = ACCENT, width_cm: float = CONTENT_W, height_cm: float = 0.18) -> None:
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    cell = table.rows[0].cells[0]
    cell.width = Cm(width_cm)
    shade(cell, color)
    table.rows[0].height = Cm(height_cm)
    cell.paragraphs[0].paragraph_format.space_after = Pt(0)
    cell.paragraphs[0].paragraph_format.space_before = Pt(0)
    run = cell.paragraphs[0].add_run("")
    run.font.size = Pt(1)


def slide(doc, title: str, subtitle: str | None = None, first: bool = False, number: int | None = None,
          bar_color: str = ACCENT) -> None:
    if not first:
        doc.add_page_break()
    if number is not None:
        num = doc.add_paragraph()
        num.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        num.paragraph_format.space_after = Pt(0)
        num.paragraph_format.space_before = Pt(0)
        run = num.add_run(f"Задание 5 · слайд {number}")
        run.font.size = Pt(8)
        run.font.color.rgb = GREY
    accent_bar(doc, bar_color)
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run(title)
    run.bold = True
    run.font.size = Pt(30)
    run.font.color.rgb = ACCENT_RGB
    if subtitle:
        sp = doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(10)
        run = sp.add_run(subtitle)
        run.font.size = Pt(14)
        run.font.color.rgb = GREY
        run.italic = True


def bullets(doc, items: list[str], size: int = 15, space: int = 6) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(space)
        run = p.add_run(item)
        run.font.size = Pt(size)


def paragraph(doc, text: str, size: int = 15, bold: bool = False, color: RGBColor | None = None,
              space_after: int = 8) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    run = p.add_run(text)
    run.font.size = Pt(size)
    run.bold = bold
    if color is not None:
        run.font.color.rgb = color


def code_block(doc, text: str, size: int = 11) -> None:
    table = doc.add_table(rows=1, cols=1)
    cell = table.rows[0].cells[0]
    shade(cell, "F3EFFA")
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(6)
    lines = text.split("\n")
    for i, line in enumerate(lines):
        run = p.add_run(line)
        run.font.name = "Consolas"
        run.font.size = Pt(size)
        if i < len(lines) - 1:
            run.add_break()


def picture(doc, path: str, max_w: float = CONTENT_W, max_h: float = 11.0) -> None:
    if not os.path.exists(path):
        paragraph(doc, f"[нет файла: {os.path.basename(path)}]", 11)
        return
    with Image.open(path) as im:
        w_px, h_px = im.size
    ratio = h_px / w_px
    width = max_w
    height = width * ratio
    if height > max_h:
        height = max_h
        width = height / ratio
    doc.add_picture(path, width=Cm(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER


def table(doc, headers: list[str], rows: list[list[str]], widths: list[float], size: int = 12):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        cell = t.rows[0].cells[i]
        cell.width = Cm(widths[i])
        cell.text = ""
        run = cell.paragraphs[0].add_run(h)
        run.bold = True
        run.font.size = Pt(size)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for row in rows:
        cells = t.add_row().cells
        for i, value in enumerate(row):
            cells[i].width = Cm(widths[i])
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(str(value))
            run.font.size = Pt(size)
            cells[i].paragraphs[0].alignment = (
                WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            )
    return t


def stats_row(doc, items: list[tuple[str, str]], height: float = 2.6) -> None:
    t = doc.add_table(rows=1, cols=len(items))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, (value, label) in enumerate(items):
        cell = t.rows[0].cells[i]
        cell.width = Cm(CONTENT_W / len(items))
        shade(cell, "F3EFFA")
        cell.text = ""
        p1 = cell.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p1.paragraph_format.space_before = Pt(8)
        p1.paragraph_format.space_after = Pt(0)
        run = p1.add_run(value)
        run.bold = True
        run.font.size = Pt(26)
        run.font.color.rgb = ACCENT_RGB
        p2 = cell.add_paragraph()
        p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p2.paragraph_format.space_after = Pt(8)
        run = p2.add_run(label)
        run.font.size = Pt(10)
        run.font.color.rgb = GREY
    t.rows[0].height = Cm(height)


def build() -> str:
    drift = load("drift_report.json")
    pycaret = load("pycaret_results.json")
    registry = load("registry_state.json")
    ab = load("ab_results.json")

    doc = Document()
    section = doc.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width = Cm(SLIDE_W)
    section.page_height = Cm(SLIDE_H)
    section.top_margin = Cm(1.0)
    section.bottom_margin = Cm(0.8)
    section.left_margin = Cm(1.6)
    section.right_margin = Cm(1.6)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(15)

    # 1 титул
    accent_bar(doc, ACCENT, CONTENT_W, 0.5)
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(60)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("ML-процесс от мониторинга до A/B теста")
    run.bold = True
    run.font.size = Pt(44)
    run.font.color.rgb = ACCENT_RGB

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("PyCaret · MLflow · Airflow · Flask · credit-g")
    run.font.size = Pt(20)
    run.font.color.rgb = GREY

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(40)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("Задание 5")
    run.bold = True
    run.font.size = Pt(26)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("Курс «Бизнес-применение машинного обучения»")
    run.font.size = Pt(16)
    run.italic = True

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(24)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(f"{date.today():%d.%m.%Y}  ·  github.com/Your-Big-Bro/business-using-homework-5")
    run.font.size = Pt(14)
    run.font.color.rgb = GREY

    # 2 задача
    slide(doc, "Задание и результат", "Пять этапов production-контура пройдены целиком", number=2)
    table(
        doc,
        ["Этап", "Что требуется", "Результат"],
        [
            ["1", "Мониторинг дрифта и запуск retraining", f"PSI по возрасту {drift['max_psi']} при пороге 0.2"],
            ["2", "AutoML через PyCaret", f"{pycaret['models_compared']} моделей, победитель {pycaret['best_model']}"],
            ["3", "Регистрация в MLflow Registry", "версия 1 в Production, версия 2 в Staging"],
            ["4", "A/B тест через Flask", "2000 заявок, деление по хешу user_id"],
            ["5", "Статистический анализ", f"вердикт: {ab['decision']}"],
        ],
        widths=[1.6, 12.0, 17.0],
        size=13,
    )
    paragraph(doc, "")
    stats_row(doc, [
        (f"{drift['max_psi']}", "PSI по возрасту"),
        (f"{pycaret['holdout_metrics']['f1']}", "F1 кандидата"),
        ("2000", "заявок в тесте"),
        ("p = 0.019", "значимость различий"),
    ])

    # 3 архитектура
    slide(doc, "Архитектура контура", "Автоматический цикл от дрифта до решения о выкатке", number=3)
    code_block(doc, """  данные credit-g  ──►  проверка дрифта  ──►  решение  ──►  переобучение PyCaret
                       PSI, KS-тест         DAG         ветка        compare_models
                                                                         │
                              MLflow Registry  ◄──  регистрация версий ◄─┘
                                     │
                        Flask A/B роутер  ──►  логи запросов  ──►  статистика  ──►  вердикт""", 10)
    paragraph(doc, "")
    bullets(doc, [
        "Airflow в Docker: пять задач, ветвление по результату проверки дрифта",
        "MLflow хранит эксперименты, метрики и версии моделей со стадиями",
        "Flask делит трафик по хешу user_id, поэтому клиент всегда в своей группе",
        "Решение о Production принимается по p-value, а не по желанию команды",
    ], size=13, space=4)

    # 4 данные и дрифт
    slide(doc, "Данные и дрифт", f"Дрифт найден в {len(drift['drifted_features'])} признаках из {len(drift['features'])}", number=4)
    table(
        doc,
        ["Признак", "PSI", "Интерпретация"],
        [[name, drift["features"][name]["psi"], drift["features"][name]["interpretation"]]
         for name in ["age", "target", "credit_amount", "purpose"]],
        widths=[6.0, 4.0, 8.0],
        size=13,
    )
    picture(doc, os.path.join(FIG, "drift_psi.png"), max_h=7.6)

    # 5 автомл
    slide(doc, "AutoML: PyCaret выбирает модель", f"Сравнено {pycaret['models_compared']} алгоритмов, логирование в MLflow включено", number=5)
    table(
        doc,
        ["Модель", "F1 на кросс-валидации"],
        [[row["model"], row["F1"]] for row in pycaret["cv_leaderboard"][:5]],
        widths=[10.0, 6.0],
        size=13,
    )
    picture(doc, os.path.join(FIG, "pycaret_compare.png"), max_h=6.9)

    # 6 реестр
    slide(doc, "MLflow Registry: версии и стадии", "Кандидат допускается к тесту только после проверки метрик", number=6)
    table(
        doc,
        ["Версия", "Роль", "Стадия", "F1"],
        [[v["version"], v["role"], v["stage"], v["f1"]] for v in registry["versions"]],
        widths=[4.0, 6.0, 5.0, 4.0],
        size=14,
    )
    paragraph(doc, "")
    bullets(doc, [
        "Версия 1: CatBoost из прошлого задания, стадия Production",
        "Версия 2: победитель PyCaret, стадия Staging",
        "Порог допуска: F1 кандидата не ниже 95 процентов от текущей модели",
        "В Production переводит только успешный A/B тест",
    ], size=14, space=6)

    # 7 airflow
    slide(doc, "Airflow: DAG прошел целиком", "Проверка дрифта, переобучение и регистрация без ручных шагов", number=7)
    picture(doc, os.path.join(SHOTS, "airflow_graph.png"), max_h=9.6)
    paragraph(doc, "Запуск 65 секунд: дрифт 2 с, переобучение 50 с, регистрация 3 с. Ветка skip пропущена, дрифт выше порога.",
              12, False, GREY, 2)

    # 8 роутер
    slide(doc, "Flask-роутер A/B теста", "Деление трафика, логирование и смена доли на лету", number=8)
    bullets(doc, [
        "Маршрутизация по хешу user_id: клиент всегда попадает в одну группу",
        "Доля трафика задается в .env и меняется через POST /admin/traffic",
        "Каждый запрос пишется в CSV: время, версия модели, признаки, предсказание, вероятность, задержка",
        "Проверка: при доле 50 процентов получилось 22/18, при 90 процентах 5/35",
    ], size=14, space=6)
    paragraph(doc, "")
    code_block(doc, 'POST /predict  {"user_id": 139, "features": {...}}\n\n{"group": "B", "model_stage": "Staging", "model_version": 2,\n "prediction": 0, "prediction_label": "good", "probability_bad": 0.0005}', 10)

    # 9 результаты
    slide(doc, "Результаты A/B теста", "2000 заявок, группы сопоставимы по составу клиентов", number=9)
    groups = ab["groups"]
    table(
        doc,
        ["Метрика", "A: Production", "B: Staging"],
        [
            ["Заявок", groups["A"]["requests"], groups["B"]["requests"]],
            ["Accuracy", groups["A"]["accuracy"], groups["B"]["accuracy"]],
            ["Precision", groups["A"]["precision"], groups["B"]["precision"]],
            ["Recall", groups["A"]["recall"], groups["B"]["recall"]],
            ["F1", groups["A"]["f1"], groups["B"]["f1"]],
            ["Доля одобрений", groups["A"]["approval_rate"], groups["B"]["approval_rate"]],
            ["Дефолтов среди одобренных", groups["A"]["bad_approval_rate"], groups["B"]["bad_approval_rate"]],
        ],
        widths=[9.0, 6.5, 6.5],
        size=12,
    )
    picture(doc, os.path.join(FIG, "ab_metrics.png"), max_h=6.2)

    # 10 вердикт
    slide(doc, "Вердикт по статистике", "Модель B не выкатывается в Production", number=10, bar_color=SECONDARY)
    tests = ab["tests"]
    table(
        doc,
        ["Проверка", "p-value", "Вывод"],
        [
            ["Хи-квадрат по правильности", f"{tests['accuracy_pvalue']:.4f}", "значимо, B хуже"],
            ["Хи-квадрат по одобрениям", f"{tests['approval_pvalue']:.4f}", "значимо"],
            ["t-тест по вероятностям", f"{tests['probability_pvalue']:.4f}", "не значимо"],
        ],
        widths=[9.0, 5.0, 8.0],
        size=13,
    )
    paragraph(doc, "")
    bullets(doc, [
        "B лучше ловит дефолты (recall 0.61 против 0.54), но значимо проигрывает в accuracy",
        "B одобряет меньше заявок и чаще одобряет дефолтных клиентов",
        "Рост F1 на 0.015 не перекрывает эти потери",
        f"Итог: {ab['decision']}",
    ], size=14, space=6)

    # 11 выводы
    slide(doc, "Выводы", "Что показал проект", number=11)
    bullets(doc, [
        "Контур работает end-to-end: дрифт, переобучение, регистрация, тест, решение",
        "Автоматика не выкатывает модель только потому, что она обучилась заново",
        "Порог допуска к тесту отделяет явно плохие модели, финальное слово за статистикой",
        "Ограничения: синтетический дрифт, малая выборка, смоделированные бизнес-метрики",
        "Следующий шаг: tune_model и A/B тест на большем трафике",
    ], size=15, space=8)
    paragraph(doc, "Репозиторий: github.com/Your-Big-Bro/business-using-homework-5", 15, True, ACCENT_RGB, 4)

    out = os.path.join(ROOT, "Homework_5_presentation.docx")
    doc.save(out)
    print("saved:", out)
    return out


if __name__ == "__main__":
    build()
