"""Автономный AutoML-агент. Запуск: python3 solution.py task.md

Читает task.md и CSV рядом (пути из task.md или рекурсивный поиск), определяет тип задачи, строит валидацию,
обучает модели в цикле AutoResearch и пишет submission.csv в каталог task.md.
Переменные окружения:
  TIME_BUDGET_SEC  — общий бюджет (по умолчанию 9000 с = 2 ч 30 мин; платформа даёт 3 ч)
  LLM_MODE         — real | mock | off (по умолчанию real при наличии OPENAI_API_KEY, иначе off)
  N_JOBS           — число потоков (по умолчанию все CPU)
  DEBUG_SUBSAMPLE  — отладка: взять не более N строк train
"""
from __future__ import annotations

import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import LOG, Budget, ExperimentLog, env_int, n_jobs, setup_logging  # noqa: E402

os.environ.setdefault("OMP_NUM_THREADS", str(n_jobs()))

START = time.time()


def load_env_file(task_dir: Path) -> None:
    """Локальная отладка: подхватывает .env из каталога задачи/решения, если переменные не заданы."""
    try:
        from dotenv import load_dotenv

        for p in (Path(__file__).resolve().parent / ".env", task_dir / ".env"):
            if p.exists():
                load_dotenv(p, override=False)
    except Exception:  # noqa: BLE001
        pass


def read_csv_safe(path: Path, nrows: int | None = None) -> pd.DataFrame:
    for kw in ({}, {"sep": ";"}, {"encoding": "cp1251"}, {"sep": "\t"}):
        try:
            df = pd.read_csv(path, nrows=nrows, low_memory=False, **kw)
            if df.shape[1] > 1 or kw:
                return df
        except Exception:  # noqa: BLE001
            continue
    return pd.read_csv(path, nrows=nrows)


def emergency_submission(task_dir: Path, files: dict, train: pd.DataFrame | None, test: pd.DataFrame | None,
                         sample: pd.DataFrame | None, spec=None) -> None:
    """Последний рубеж: константное предсказание, чтобы submission.csv точно существовал."""
    out = task_dir / "submission.csv"
    if out.exists():
        LOG.warning("аварийный режим: submission.csv уже существует, не трогаю")
        return
    try:
        if sample is not None and len(sample.columns) >= 2:
            sub = sample.copy()
            tgt = sub.columns[1]
            if train is not None and spec is not None and spec.target_col in train.columns:
                y = train[spec.target_col].dropna()
                if pd.api.types.is_numeric_dtype(y) and spec.task_type == "regression":
                    sub[tgt] = float(y.median())
                else:
                    sub[tgt] = y.mode().iloc[0]
            elif train is not None:
                only = [c for c in train.columns if test is not None and c not in test.columns]
                if only:
                    y = train[only[-1]].dropna()
                    sub[tgt] = float(y.median()) if pd.api.types.is_numeric_dtype(y) else y.mode().iloc[0]
            if test is not None and len(test) == len(sub) and sub.columns[0] in test.columns:
                sub[sub.columns[0]] = test[sub.columns[0]].values
            sub.to_csv(out, index=False)
            LOG.warning("аварийный submission.csv записан из sample_submission (константа)")
            return
        if test is not None and train is not None:
            only = [c for c in train.columns if c not in test.columns]
            tgt = only[-1] if only else "target"
            idc = test.columns[0]
            y = train[tgt].dropna() if tgt in train.columns else pd.Series([0])
            val = float(y.median()) if pd.api.types.is_numeric_dtype(y) else y.mode().iloc[0]
            pd.DataFrame({idc: test[idc].values, tgt: val}).to_csv(out, index=False)
            LOG.warning("аварийный submission.csv записан из test.csv (константа)")
    except Exception as e:  # noqa: BLE001
        LOG.error("аварийная запись не удалась: %s", e)


def main(argv: list[str]) -> int:
    task_md = Path(argv[1] if len(argv) > 1 else "task.md").resolve()
    if not task_md.exists():
        # возможно, передан каталог
        if task_md.is_dir() and (task_md / "task.md").exists():
            task_md = task_md / "task.md"
        else:
            print(f"task.md не найден: {task_md}", file=sys.stderr)
            return 2
    task_dir = task_md.parent
    work_dir = task_dir / "_agent_work"
    setup_logging(work_dir)
    load_env_file(task_dir)
    total = env_int("TIME_BUDGET_SEC", 9000)
    # резерв на финальную запись: 8% бюджета, но от 30 с до 600 с и не больше трети бюджета
    reserve = int(min(max(30, total * 0.08), 600, total / 3))
    budget = Budget(total_sec=total, reserve_sec=reserve)
    budget.start = START
    LOG.info("старт: task=%s budget=%ds reserve=%ds cpu=%s/%s python=%s", task_md, total, reserve, n_jobs(), os.cpu_count(),
             sys.version.split()[0])

    import llm
    from research import Researcher
    from task_parser import build_spec, locate_files, read_dictionary

    LOG.info("LLM режим: %s, модель: %s", llm.mode(), llm.model_name())
    task_text = task_md.read_text(encoding="utf-8", errors="ignore")
    stale = task_dir / "submission.csv"
    if stale.exists():
        try:
            stale.replace(work_dir / "submission_previous.csv")
            LOG.warning("старый submission.csv перемещён в _agent_work/submission_previous.csv")
        except Exception as e:  # noqa: BLE001
            LOG.warning("не удалось убрать старый submission.csv: %s", e)
    files: dict = {"train": None, "test": None, "sample": None, "dict": None}
    try:
        files = locate_files(task_md, task_text)
    except Exception as e:  # noqa: BLE001
        LOG.error("поиск файлов упал: %s", e)
    train = test = sample = None
    spec = None
    try:
        if files["train"] is None or files["test"] is None:
            raise FileNotFoundError("train.csv / test.csv не найдены")
        train = read_csv_safe(files["train"])
        test = read_csv_safe(files["test"])
        sample = read_csv_safe(files["sample"]) if files["sample"] else None
        dict_df = read_dictionary(files["dict"])
        LOG.info("train %s, test %s, sample %s", train.shape, test.shape, None if sample is None else sample.shape)
        sub_n = env_int("DEBUG_SUBSAMPLE", 0)
        if sub_n and len(train) > sub_n:
            train = train.sample(n=sub_n, random_state=0).reset_index(drop=True)
            LOG.warning("DEBUG_SUBSAMPLE: train урезан до %d строк", len(train))
        spec = build_spec(task_md, train, test, files, task_text, sample, dict_df)
        if spec.is_classification() and not sub_n and train[spec.target_col].isna().any() \
                and not pd.api.types.is_numeric_dtype(train[spec.target_col]):
            # строки "None"/"NA"/"null" могли быть настоящими метками классов — перечитываем таргет без NA-токенов
            try:
                raw = pd.read_csv(files["train"], usecols=[spec.target_col], dtype=str, keep_default_na=False)[spec.target_col]
                if len(raw) == len(train) and raw.str.strip().ne("").all():
                    LOG.warning("метки классов вида None/NA восстановлены как строки (%d строк)", int(train[spec.target_col].isna().sum()))
                    train[spec.target_col] = raw.str.strip().values
                    spec.classes = sorted(train[spec.target_col].unique().tolist(), key=str)
            except Exception as e:  # noqa: BLE001
                LOG.warning("перечитать таргет не удалось: %s", e)
        xlog = ExperimentLog(work_dir / "experiments.jsonl")
        researcher = Researcher(spec, train, test, sample, budget, xlog, task_text)
        try:
            researcher.run()
        except Exception as e:  # noqa: BLE001
            LOG.error("исследование прервано: %s\n%s", e, traceback.format_exc())
            if researcher.best is not None:
                researcher.write_best("after_error")
        if not (task_dir / "submission.csv").exists():
            emergency_submission(task_dir, files, train, test, sample, spec)
    except Exception as e:  # noqa: BLE001
        LOG.error("критическая ошибка: %s\n%s", e, traceback.format_exc())
        emergency_submission(task_dir, files, train, test, sample, spec)
    ok = (task_dir / "submission.csv").exists()
    LOG.info("завершено за %.0fs, submission.csv: %s", time.time() - START, "есть" if ok else "НЕТ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
