# Образ для Airflow с зависимостями проекта.
# Базовый образ на Python 3.11: PyCaret 3.3.2 официально поддерживает 3.11,
# поэтому патч проверки версии (tools/patch_pycaret.py) здесь не нужен.
FROM apache/airflow:2.10.5-python3.11

COPY requirements-container.txt /tmp/requirements-container.txt
RUN pip install --no-cache-dir -r /tmp/requirements-container.txt

# libgomp1 нужен CatBoost и LightGBM: в slim-образе нет OpenMP рантайма
USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
USER airflow

# Каталог проекта монтируется в /opt/airflow/project через docker-compose
WORKDIR /opt/airflow/project
