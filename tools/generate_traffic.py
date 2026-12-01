"""Генератор трафика для A/B теста.

Берет размеченные строки из artifacts/holdout.csv (истинная метка известна)
и отправляет их в Flask-роутер. Для каждой заявки сохраняет request_id и
истинную метку, чтобы потом посчитать качество моделей A и B.

Запуск (при работающем app.py):
    python tools/generate_traffic.py --requests 2000
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
import urllib.error
import urllib.request
import uuid

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ROUTER = os.getenv("ROUTER_URL", "http://127.0.0.1:8000")
GROUND_TRUTH = os.path.join(ROOT, "logs", "ab_ground_truth.csv")
TARGET = "target"


def post(payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(f"{ROUTER}/predict", data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.load(r)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=2000, help="сколько заявок отправить")
    parser.add_argument("--delay-ms", type=float, default=0, help="пауза между запросами")
    args = parser.parse_args()

    data = pd.read_csv(os.path.join(ROOT, "artifacts", "holdout.csv"))
    features_cols = [c for c in data.columns if c != TARGET]
    rows = data[features_cols].to_dict(orient="records")
    labels = data[TARGET].tolist()
    print(f"источник заявок: artifacts/holdout.csv, строк {len(rows)}, "
          f"доля bad {sum(labels) / len(labels):.1%}")

    os.makedirs(os.path.dirname(GROUND_TRUTH), exist_ok=True)
    groups = {"A": 0, "B": 0}
    errors = 0
    started = time.perf_counter()

    with open(GROUND_TRUTH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["request_id", "user_id", "true_label"])
        writer.writeheader()

        for i in range(args.requests):
            idx = i % len(rows)
            request_id = uuid.uuid4().hex[:12]
            user_id = 100000 + i
            payload = {"request_id": request_id, "user_id": user_id, "features": rows[idx]}
            try:
                response = post(payload)
                groups[response["group"]] += 1
            except urllib.error.URLError as exc:
                errors += 1
                print(f"ошибка запроса {i}: {exc}")
                continue
            writer.writerow({"request_id": request_id, "user_id": user_id, "true_label": labels[idx]})
            if args.delay_ms:
                time.sleep(args.delay_ms / 1000)

            if (i + 1) % 500 == 0:
                print(f"  отправлено {i + 1}, A={groups['A']}, B={groups['B']}")

    elapsed = time.perf_counter() - started
    print(f"готово: {args.requests - errors} заявок за {elapsed:.1f} с, "
          f"скорость {(args.requests - errors) / elapsed:.0f} в секунду")
    print(f"распределение: A={groups['A']}, B={groups['B']}")
    print(f"истинные метки сохранены в {os.path.relpath(GROUND_TRUTH, ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
