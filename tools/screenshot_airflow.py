"""Скриншоты Airflow UI для отчета: список DAG, граф задач и сетка запусков.

Запуск (нужен работающий контейнер с Airflow):
    python tools/screenshot_airflow.py [run_id]
"""
from __future__ import annotations

import os
import sys

from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SHOTS = os.path.join(ROOT, "artifacts", "screenshots")
BASE = "http://127.0.0.1:8080"
USER = os.getenv("AIRFLOW_USER", "admin")
PASSWORD = os.getenv("AIRFLOW_PASSWORD", "admin123")
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


def main() -> int:
    os.makedirs(SHOTS, exist_ok=True)
    run_id = sys.argv[1] if len(sys.argv) > 1 else None

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, executable_path=EDGE)
        page = browser.new_page(viewport={"width": 1600, "height": 1000}, device_scale_factor=1.5)

        page.goto(f"{BASE}/login", wait_until="domcontentloaded")
        page.fill("input#username", USER)
        page.fill("input#password", PASSWORD)
        page.click("input[type=submit]")
        page.wait_for_timeout(3000)
        print("вход выполнен")

        pages = {
            "airflow_dags.png": f"{BASE}/dags",
            "airflow_graph.png": f"{BASE}/dags/credit_retraining_pipeline/graph"
            + (f"?dag_run_id={run_id}" if run_id else ""),
            "airflow_grid.png": f"{BASE}/dags/credit_retraining_pipeline/grid",
        }
        for name, url in pages.items():
            page.goto(url, wait_until="domcontentloaded")
            page.wait_for_timeout(5000)
            path = os.path.join(SHOTS, name)
            page.screenshot(path=path, full_page=False)
            print(f"  сохранен {name} ({os.path.getsize(path) // 1024} КБ)")

        browser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
