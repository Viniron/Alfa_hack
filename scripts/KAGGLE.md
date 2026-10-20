# Полный прогон решения на Kaggle (пошагово, ~15 минут настройки)

Зачем: у Kaggle бесплатно 4 CPU и 30 ГБ RAM, можно прогнать решение с полным бюджетом 3 часа, не занимая ноутбук.
LLM на Kaggle не используем (`LLM_MODE=off`) — интернет там выключаем, ключ никуда не загружаем.

## Шаг 1. Подготовить файлы на компьютере
1. Собрать архив решения: в корне проекта выполнить
   ```bash
   C:\Users\Vaint\venvs\alfa\Scripts\python.exe scripts\build_zip.py
   ```
   Появится `dist/solution.zip`.
2. Подготовить папку с данными одной задачи, например `data/task1_energy` (внутри `task.md` и папка `regression/...`).
   Запаковать её содержимое в `task1_energy.zip` (правой кнопкой → «Сжать в ZIP»). Так же для `task2_cyber`.

## Шаг 2. Загрузить данные как Dataset
1. Открыть https://www.kaggle.com → войти → слева «Datasets» → «+ New Dataset».
2. Перетащить `solution.zip`, `task1_energy.zip`, `task2_cyber.zip` (Kaggle сам распакует ZIP при загрузке).
3. Название: `alfa-automl`. Visibility: Private. Нажать «Create».
   Файлы будут доступны в ноутбуке по пути `/kaggle/input/alfa-automl/`.
   Проверь структуру на странице датасета: должны быть `solution.py`, `requirements.txt`, папка `task1_energy/task.md` и т.д.
   (если Kaggle положил содержимое архива в подпапку `solution/` — ниже поправь путь).

## Шаг 3. Создать Notebook
1. «Code» → «+ New Notebook». Справа в «Settings»: Accelerator = None (CPU), Internet = **On** (нужен только для pip install),
   Persistence = Files only (не обязательно).
2. В правой панели «Input» → «+ Add Input» → найти свой датасет `alfa-automl` → добавить.
3. Вставить ячейки ниже и запускать по очереди (Shift+Enter).

### Ячейка 1 — копирование и установка пакетов (2–5 минут)
```python
import os, shutil, glob
SRC = "/kaggle/input/alfa-automl"
# если файлы лежат в подпапке — найдём solution.py автоматически
sol = glob.glob(f"{SRC}/**/solution.py", recursive=True)[0]
SOL_DIR = os.path.dirname(sol)
print("solution:", SOL_DIR)
for task in ["task1_energy", "task2_cyber"]:
    src = glob.glob(f"{SRC}/**/{task}/task.md", recursive=True)[0]
    shutil.copytree(os.path.dirname(src), f"/kaggle/working/{task}", dirs_exist_ok=True)
    for f in glob.glob(f"{SOL_DIR}/*.py") + [f"{SOL_DIR}/requirements.txt"]:
        shutil.copy(f, f"/kaggle/working/{task}/")
print(os.listdir("/kaggle/working/task1_energy"))
```
```python
# ставим только нужные библиотеки нужных версий (полный requirements.txt с torch/autogluon ставится слишком долго)
!pip install -q numpy==1.26.4 pandas==2.2.3 scikit-learn==1.5.2 lightgbm==4.6.0 catboost==1.2.8 xgboost==2.1.4 optuna==4.2.1 openai==1.68.2 python-dotenv==1.0.1 psutil==6.1.1
```

### Ячейка 2 — запуск задачи 1 (до 3 часов)
```python
%cd /kaggle/working/task1_energy
!LLM_MODE=off TIME_BUDGET_SEC=9000 N_JOBS=4 python3 solution.py task.md 2>&1 | tee run.log
```

### Ячейка 3 — запуск задачи 2 (до 3 часов)
```python
%cd /kaggle/working/task2_cyber
!LLM_MODE=off TIME_BUDGET_SEC=9000 N_JOBS=4 python3 solution.py task.md 2>&1 | tee run.log
```
Важно: лимит сессии Kaggle — 12 часов, обе задачи по 2,5 часа укладываются. Можно запустить ячейки 2 и 3 и уйти.
Если хочется быстрее проверить, что всё работает: `TIME_BUDGET_SEC=900`.

### Ячейка 4 — результаты
```python
%cd /kaggle/working
!ls -la task1_energy/submission.csv task2_cyber/submission.csv
!tail -n 5 task1_energy/_agent_work/agent.log
!tail -n 5 task2_cyber/_agent_work/agent.log
!zip -r results.zip task1_energy/submission.csv task1_energy/run.log task1_energy/_agent_work/experiments.jsonl \
                   task2_cyber/submission.csv task2_cyber/run.log task2_cyber/_agent_work/experiments.jsonl
```

## Шаг 4. Скачать результаты
В правой панели «Output» появится `results.zip` → скачать. Внутри `submission.csv` и логи каждой задачи.
Итоговую CV-метрику искать в `run.log` по слову `ИТОГ`.

## Если что-то пошло не так
- `ModuleNotFoundError` → не выполнилась ячейка с pip install, повторить её.
- `task.md не найден` → проверить пути в ячейке 1 (печать `os.listdir`).
- Ячейка «висит» долго — это нормально, обучение идёт; смотреть прогресс можно в выводе (строки `fold k/5`).
