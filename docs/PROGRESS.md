# Прогресс

## 2026-10-20 (вечер, подготовка)
- Прочитаны оба PDF, составлен конспект (`docs/TASK_SUMMARY.md`) и план (`docs/PLAN.md`).
- Создана структура проекта, `.env` с ключом (в .gitignore), `requirements.txt`, git init, первый коммит.
- Получены от пользователя `reference/baseline.py` и данные обеих задач; распакованы в `data/` в раскладке платформы
  (task.md в корне задачи, CSV в `regression/participants/` и `multiclass/participants/`).
- Написан бриф ночной сессии `docs/NIGHT_BRIEF.md` и стартовый промпт `docs/START_PROMPT.md`.
- Docker Desktop установлен, но демон не запущен. venv ещё не создан, пакеты не установлены.

## Сроки
- 2026-10-23: нужен хороший рабочий прототип (команда из 6 человек объединяет прототипы).
- 2026-10-26: дедлайн сдачи.

## 2026-10-21 ~00:30 (ночная сессия, Шаги 0–2)
- Шаг 0: keep-awake включён, документы прочитаны, `.env` не в git, Docker-демон работает.
- Шаг 1: venv `C:/Users/Vaint/venvs/alfa` создан; ядро пакетов ставится в фоне (сеть ~300 кБ/с, медленно).
  Скрипты готовы: `scripts/build_zip.py`, `run_local.ps1`, `run_docker.ps1`, `check_submission.py`, `Dockerfile`
  (core-requirements), `make_synthetic.py`, `smoke_llm.py`, `KAGGLE.md`.
- Шаг 2: написан весь скелет агента в `solution/` (solution, common, llm, task_parser, preprocess, validation, models,
  research, submit). Синтаксис проверен, прогонов ещё не было (ждём установку пакетов).

## 2026-10-20 23:45 (Шаги 2–5 проверены на smoke-прогонах)
- Пакеты ядра установлены. Smoke-прогоны (20k строк, 600 с, LLM off): задача 1 — RMSE CV 44.45 (бленд lgb+catboost),
  задача 2 — Macro F1 CV 0.601 (class_weight + бленд + подбор весов классов). Оба submission.csv валидны.
- Стресс-тесты `data/private_like/*` (5 синтетических задач: бинарная ROC-AUC, F1 с пропусками, регрессия без словаря
  и sample_submission, даты+текст+RMSLE, мультикласс 500 строк с редким классом): все завершаются, submission валиден.
- Mock-режим LLM проверен (спецификация, план, объяснение). Реальный API не вызывался.
- Идёт: полный прогон задачи 1 (`C:/Users/Vaint/alfa_runs/t1_full`, бюджет 5400 с), сборка Docker-образа.

## 2026-10-21 00:10
- Docker-образ `alfa-automl:py312` собран (3,7 ГБ, core-requirements), `scripts/run_docker.ps1` проверен на синтетике,
  определение CPU учитывает `--cpus` (cgroup). `dist/solution.zip` собирается (33 КБ, 9 .py + requirements.txt).
- В агент добавлены: адаптивная оценка стоимости гипотез по времени полной модели, CatBoost с компенсацией lr при
  нехватке итераций, перепланирование очереди гипотез LLM каждые 3 эксперимента (mock проверен).
- Идёт полный прогон задачи 1 (старый код, бюджет 5400 с): после fe1 RMSE CV 41.64, тюнинг/fe2 в работе.

## Следующий шаг
Дождаться t1_full → запустить t2_full (новый код, LLM_MODE=mock, 5400 с) → при наличии времени повторить t1_full новым кодом →
MORNING_REPORT.
