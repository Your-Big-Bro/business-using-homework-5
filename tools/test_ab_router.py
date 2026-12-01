"""Быстрая проверка A/B роутера: маршрутизация, логирование, смена доли трафика.

Запуск при работающем app.py:
    python tools/test_ab_router.py
"""
from __future__ import annotations

import json
import os
import urllib.request

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BASE = os.getenv("ROUTER_URL", "http://127.0.0.1:8000")
TOKEN = os.getenv("ADMIN_TOKEN", "demo-token")


def post(path: str, payload: dict, token: str | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(f"{BASE}{path}", data=data, headers={"Content-Type": "application/json"})
    if token:
        req.add_header("X-Admin-Token", token)
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.load(r)


def get(path: str) -> dict:
    with urllib.request.urlopen(f"{BASE}{path}", timeout=15) as r:
        return json.load(r)


def main() -> int:
    holdout = pd.read_csv(os.path.join(ROOT, "artifacts", "holdout.csv")).drop(columns=["target"])
    rows = holdout.head(5).to_dict(orient="records")

    print("1. Проверка распределения при доле B = 50 процентов")
    groups = {"A": 0, "B": 0}
    for user_id in range(1, 41):
        features = rows[user_id % len(rows)]
        result = post("/predict", {"user_id": user_id, "features": features})
        groups[result["group"]] += 1
    print(f"   запросов 40, A={groups['A']}, B={groups['B']}")

    state = get("/admin/state")
    print(f"   счетчики сервиса: {state['counts']}")

    print("2. Меняем долю на 90 процентов и проверяем сдвиг")
    print("   ответ админки:", post("/admin/traffic", {"share_b": 0.9}, token=TOKEN))
    groups = {"A": 0, "B": 0}
    for user_id in range(100, 140):
        features = rows[user_id % len(rows)]
        result = post("/predict", {"user_id": user_id, "features": features})
        groups[result["group"]] += 1
    print(f"   запросов 40, A={groups['A']}, B={groups['B']}")

    print("3. Возвращаем 50 процентов")
    print("   ответ админки:", post("/admin/traffic", {"share_b": 0.5}, token=TOKEN))

    log_path = os.path.join(ROOT, "logs", "ab_requests.csv")
    log = pd.read_csv(log_path)
    print(f"4. Лог запросов: {len(log)} строк, колонки: {list(log.columns)}")
    print("   пример строки:")
    print("  ", log.iloc[-1].to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
