# Имитация платформы: python 3.12 + ядро requirements.txt организаторов (те же версии, без torch/autogluon — см. DECISIONS).
# Сборка (из корня проекта): docker build -t alfa-automl:py312 -f scripts/Dockerfile .
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 build-essential && rm -rf /var/lib/apt/lists/*
WORKDIR /build
COPY scripts/requirements_core.txt /build/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
WORKDIR /task
