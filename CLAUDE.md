# Альфа-Хакатон: AI-агент для AutoML

Язык общения с пользователем: русский. Пользователь не ML-специалист — объяснять просто, сложное делать самому.

## Суть задачи (кратко)
Сделать `solution.py` — автономного AI-агента, который по `task.md` + CSV-файлам сам определяет тип ML-задачи,
строит валидацию, обучает модели, гоняет цикл AutoResearch (гипотеза → эксперимент → оценка) и пишет `submission.csv`.
Полное описание: `reference/case_automl.pdf`, `reference/keys_instruction.pdf`, конспект в `docs/TASK_SUMMARY.md`.

## Жёсткие ограничения платформы (НЕ НАРУШАТЬ)
- Запуск: `python3 solution.py task.md` в каталоге задачи; результат — `submission.csv` рядом с `task.md`.
- В ZIP только корневые `.py` + `requirements.txt`. Подпапки НЕ копируются → весь код решения в `solution/` плоско.
- Python 3.12, 8 CPU, 32 GB RAM, **3 часа** на задачу, нет интернета (кроме LLM-прокси), нет pip install.
- Только библиотеки из `requirements.txt` (список зафиксирован, версии точные).
- LLM: только через env `OPENAI_BASE_URL` / `OPENAI_API_KEY` / `OPENAI_MODEL` (клиент `OpenAI()` без аргументов).
  Никаких захардкоженных ключей/адресов в коде. Модель: Qwen3.8-27B, бюджет 600 руб/день на всю команду.
- Предобученные модели запрещены. Обучение только на данных кейса.
- 3 сабмита в день на команду (сброс 00:00 МСК). Бюджет LLM сбрасывается в 03:00 МСК.
- Private: 2 неизвестные задачи, запускается ПОСЛЕДНЯЯ версия с лучшим public score → код должен быть универсальным.

## Правила работы в этом репозитории
- **Секреты**: ключ лежит в `.env` (в .gitignore). Никогда не вставлять ключ в код, логи, коммиты, md-файлы, чаты.
- **Не тратить токены Qwen**: локальные запуски — с `LLM_MODE=mock` (заглушка) или `LLM_MODE=off`.
  Реальные вызовы LLM делает только пользователь сам. Если нужен прогон с живой моделью — попросить пользователя.
- **Безопасность по времени**: агент ВСЕГДА пишет первый `submission.csv` в первые минуты (быстрый baseline),
  затем только перезаписывает его лучшим вариантом. Любая ошибка в эксперименте не должна ронять процесс.
- **Честная валидация**: решения принимаются только по CV на train. Никакого подгона под тест.
- **Без LLM тоже работает**: все LLM-вызовы обёрнуты в fallback на эвристики. Падение прокси ≠ падение решения.
- Каждое изменение архитектуры фиксировать в `docs/DECISIONS.md`, прогресс — в `docs/PROGRESS.md`.
- Эксперименты и их метрики логировать в `experiments/` (JSON-строки), чтобы не повторяться.
- Коммиты в git делать после каждого завершённого этапа из `docs/PLAN.md`.

## Структура
```
solution/          # ВСЁ, что уходит в ZIP (плоско: solution.py, модули *.py, requirements.txt)
scripts/           # локальные утилиты: сборка zip, запуск в docker, проверка формата, smoke-тесты
data/<task>/       # train.csv, test.csv, data_dictionary.csv, sample_submission.csv, task.md (НЕ в git)
reference/         # исходные PDF и baseline.py от организаторов
docs/              # TASK_SUMMARY, PLAN, DECISIONS, PROGRESS
experiments/       # логи локальных прогонов
```

## Факты из данных и baseline (проверено 2026-10-20)
- В `task.md` пути к CSV указаны относительно каталога task.md и ведут в ПОДПАПКИ:
  задача 1 → `regression/participants/*.csv`, задача 2 → `multiclass/participants/*.csv`.
  Локальная раскладка повторяет это: `data/task1_energy/task.md` + `data/task1_energy/regression/participants/`.
  Агент обязан брать пути из task.md, а при неудаче искать CSV рекурсивно. `submission.csv` пишется рядом с task.md.
- `sample_submission.csv`: задача 1 `id,site_eui` (нули), задача 2 `id,attack_cat` (все `Normal`). Порядок строк = test.csv.
- `data_dictionary.csv`: `feature,role,dtype,unit,description_ru`; role ∈ {id, feature, target}, dtype ∈ {numeric, category, ...}.
- `reference/baseline.py` организаторов: LLM-агент с одним инструментом run_python (чистый subprocess, таймаут 1800 с),
  модель строго из env `OPENAI_MODEL`, системный промпт «предложи самую простую ml-модель». Использует пакет `mcp`,
  которого НЕТ в requirements.txt — нам он не нужен, работаем напрямую через `openai`.
- Задача 2: 10 классов, сильный дисбаланс (Worms, Shellcode, Analysis редкие), категории `proto`, `service`, `state`, «-» = нет сервиса.
- Задача 1: таргет `site_eui` в исходной шкале, 60 категорий `facility_type`, пропуски в `year_built`, `energy_star_rating`.

## Локальная среда
- Машина пользователя: Windows 11, 4 логических CPU, 10 GB RAM, Python 3.12
  (`C:\Users\Vaint\AppData\Local\Programs\Python\Python312\python.exe`), Docker есть, ~150 GB свободно.
  Это намного слабее платформы (8 CPU / 32 GB) → локально тестировать на сабсемплах и с уменьшенным
  бюджетом времени (переменная `TIME_BUDGET_SEC`).
- Проект лежит в OneDrive → venv и тяжёлые временные файлы держать ВНЕ OneDrive: venv `C:\Users\Vaint\venvs\alfa`,
  рабочие каталоги прогонов `C:\Users\Vaint\alfa_runs\`.
- Docker Desktop установлен (29.x), но демон может быть не запущен. Проверять `docker info`; если не работает — venv.
- Проверка перед сдачей: `scripts/build_zip.py` → `scripts/run_local.ps1` / `scripts/run_docker.ps1` (имитация платформы) → `scripts/check_submission.py`.

## Чек-лист перед каждой сдачей
1. ZIP содержит solution.py, requirements.txt, модули — всё в корне, без папок.
2. Прогон в Docker-образе `python:3.12` с `requirements.txt` прошёл на обеих публичных задачах.
3. `submission.csv` совпадает по формату с `sample_submission.csv` (колонки, число строк, порядок id).
4. Общее время прогона с запасом < 3 ч (целевой бюджет внутри агента ≈ 2 ч 30 мин).
5. В коде нет ключей и адресов.
