"""Разбор задачи: поиск CSV, чтение task.md и data_dictionary, определение id/target/типа/метрики.

Порядок: эвристики (regex, словарь данных, структура train/test) → при наличии LLM — уточнение в JSON →
проверка ответа LLM на согласованность с данными (LLM не может назначить несуществующую колонку).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import llm
from common import LOG

REGRESSION = "regression"
BINARY = "binary"
MULTICLASS = "multiclass"

# метрика → (направление, тип задачи-подсказка)
METRIC_PATTERNS: list[tuple[str, str, str]] = [
    (r"\bmacro[\s_-]*f1\b|f1[\s_-]*macro|average\s*=\s*[\"']macro", "macro_f1", "max"),
    (r"\bweighted[\s_-]*f1\b", "weighted_f1", "max"),
    (r"\broc[\s_-]*auc\b|\bauc\b|auroc", "roc_auc", "max"),
    (r"\bpr[\s_-]*auc\b|average[\s_-]*precision", "pr_auc", "max"),
    (r"\bf1\b|f1[\s_-]*score", "f1", "max"),
    (r"\baccuracy\b|\bтопност", "accuracy", "max"),
    (r"\blog[\s_-]*loss\b|cross[\s_-]*entropy|логлосс", "logloss", "min"),
    (r"\brmsle\b", "rmsle", "min"),
    (r"\brmse\b|root mean squared", "rmse", "min"),
    (r"\bmae\b|mean absolute error|средн\w+ абсолютн", "mae", "min"),
    (r"\bmape\b", "mape", "min"),
    (r"\bmse\b|mean squared error", "mse", "min"),
    (r"\br2\b|r\^2|r²|коэффициент детерминации", "r2", "max"),
]


PERIOD_COL = "__period"  # производный номер периода, если время задано датами


@dataclass
class TaskSpec:
    task_dir: Path
    train_path: Path
    test_path: Path
    sample_path: Path | None
    dict_path: Path | None
    id_col: str
    target_col: str
    task_type: str  # regression | binary | multiclass
    metric: str
    direction: str  # min | max
    sub_target_col: str  # имя колонки предсказания в submission
    classes: list[Any] = field(default_factory=list)
    cat_cols_hint: list[str] = field(default_factory=list)
    time_col: str | None = None
    notes: str = ""
    source: str = "heuristic"

    def is_classification(self) -> bool:
        return self.task_type in (BINARY, MULTICLASS)

    def describe(self) -> str:
        return (f"type={self.task_type} target={self.target_col} id={self.id_col} metric={self.metric}({self.direction}) "
                f"classes={len(self.classes) if self.classes else '-'} time_col={self.time_col} source={self.source}")


# ---------------------------------------------------------------- поиск файлов
def _find_csv_mentions(task_text: str, task_dir: Path) -> list[Path]:
    paths = []
    for m in re.finditer(r"[`'\"]?([\w\-./\\]+\.csv)[`'\"]?", task_text):
        rel = m.group(1).strip("`'\"").replace("\\", "/")
        p = (task_dir / rel).resolve()
        if p.exists() and p.is_file() and p.name.lower() != "submission.csv" and p not in paths:
            paths.append(p)
    return paths


def _recursive_find(task_dir: Path, name_pattern: str) -> list[Path]:
    out = []
    try:
        for p in task_dir.rglob("*.csv"):
            if "_agent_work" in p.parts or p.name.lower() == "submission.csv":
                continue
            if re.search(name_pattern, p.name, flags=re.I):
                out.append(p)
    except Exception:  # noqa: BLE001
        pass
    return sorted(out, key=lambda p: len(p.parts))


def locate_files(task_md: Path, task_text: str) -> dict[str, Path | None]:
    task_dir = task_md.parent.resolve()
    mentioned = _find_csv_mentions(task_text, task_dir)
    found: dict[str, Path | None] = {"train": None, "test": None, "sample": None, "dict": None}

    def pick(key: str, pattern: str) -> None:
        for p in mentioned:
            if re.search(pattern, p.name, flags=re.I) and found[key] is None:
                found[key] = p
        if found[key] is None:
            cands = _recursive_find(task_dir, pattern)
            if cands:
                found[key] = cands[0]

    pick("train", r"train")
    pick("test", r"test")
    pick("sample", r"sample|submission")
    pick("dict", r"dict|словар|description")
    if found["sample"] is not None and found["sample"] == found["test"]:
        found["sample"] = None
    if found["train"] is None or found["test"] is None:
        # последний шанс: любые два csv — больший с лишней колонкой = train
        all_csv = [p for p in _recursive_find(task_dir, r".*") if p not in (found["sample"], found["dict"])]
        LOG.warning("train/test не найдены по именам, кандидаты: %s", [p.name for p in all_csv])
        if len(all_csv) >= 2:
            sizes = {p: p.stat().st_size for p in all_csv}
            ordered = sorted(all_csv, key=lambda p: -sizes[p])
            found["train"] = found["train"] or ordered[0]
            found["test"] = found["test"] or ordered[1]
    def _rel(v: Path | None) -> str | None:
        if v is None:
            return None
        try:
            return str(v.relative_to(task_dir))
        except ValueError:
            return str(v)

    LOG.info("файлы: %s", {k: _rel(v) for k, v in found.items()})
    return found


# ---------------------------------------------------------------- словарь данных
def read_dictionary(path: Path | None) -> pd.DataFrame | None:
    if path is None:
        return None
    try:
        d = pd.read_csv(path)
        d.columns = [str(c).strip().lower() for c in d.columns]
        if "feature" not in d.columns:
            # возможно, первая колонка — имя признака
            d = d.rename(columns={d.columns[0]: "feature"})
        for c in ("role", "dtype"):
            if c in d.columns:
                d[c] = d[c].astype(str).str.strip().str.lower()
        d["feature"] = d["feature"].astype(str).str.strip()
        return d
    except Exception as e:  # noqa: BLE001
        LOG.warning("не удалось прочитать словарь: %s", e)
        return None


# ---------------------------------------------------------------- эвристики
def _detect_metric(text: str) -> tuple[str, str] | None:
    low = text.lower()
    # ищем сначала в разделе про метрику/оценку
    section = ""
    m = re.search(r"(метрик|metric|оценк|evaluation|что предсказать|scoring)[\s\S]{0,1500}", low)
    if m:
        section = m.group(0)
    for scope in (section, low):
        if not scope:
            continue
        hits = []
        for pat, name, direction in METRIC_PATTERNS:
            mm = re.search(pat, scope)
            if mm:
                hits.append((mm.start(), name, direction))
        if hits:
            # приоритет: явно выделенная "основная" метрика — берём первое упоминание в разделе
            hits.sort()
            return hits[0][1], hits[0][2]
    return None


def _detect_type_hint(text: str) -> str | None:
    low = text.lower()
    if re.search(r"многокласс|multi-?class|мультикласс|несколько классов", low):
        return MULTICLASS
    if re.search(r"бинарн|binary|двухкласс|two-class", low):
        return BINARY
    if re.search(r"регресси|regression|rmse|mae\b|предсказать (значение|число|величин)", low):
        return REGRESSION
    if re.search(r"классифик|classif|class\b", low):
        return MULTICLASS  # уточним по данным
    return None


def _infer_type_from_target(y: pd.Series, dtype_hint: str | None, type_hint: str | None,
                            metric: str | None) -> str:
    y = y.dropna()
    nun = y.nunique()
    is_num = pd.api.types.is_numeric_dtype(y)
    if nun == 2:
        return BINARY
    if not is_num:
        return MULTICLASS
    if dtype_hint and dtype_hint.startswith(("cat", "str", "obj", "bin", "label", "class")):
        return BINARY if nun == 2 else MULTICLASS
    if metric in ("macro_f1", "weighted_f1", "f1", "accuracy", "roc_auc", "pr_auc", "logloss"):
        return BINARY if nun == 2 else MULTICLASS
    if metric in ("rmse", "mae", "mse", "rmsle", "mape", "r2"):
        return REGRESSION
    if type_hint == REGRESSION:
        return REGRESSION
    # непрерывный (дробный, много уникальных) таргет — регрессия, что бы ни говорил текст
    if is_num and not np.allclose(y.values, np.round(y.values)) and nun > max(50, 0.02 * len(y)):
        return REGRESSION
    if type_hint in (BINARY, MULTICLASS):
        return MULTICLASS
    # числовой таргет: целочисленный с малым числом уникальных → классификация
    is_int = np.allclose(y.values, np.round(y.values))
    if is_int and nun <= 20 and nun < 0.05 * len(y):
        return MULTICLASS
    return REGRESSION


def _choose_id(train: pd.DataFrame, test: pd.DataFrame, dict_df: pd.DataFrame | None,
               sample: pd.DataFrame | None) -> str | None:
    if dict_df is not None and "role" in dict_df.columns:
        ids = dict_df.loc[dict_df["role"].str.contains("id", na=False), "feature"].tolist()
        for c in ids:
            if c in test.columns:
                return c
    if sample is not None and sample.columns[0] in test.columns:
        return sample.columns[0]
    for c in ("id", "ID", "Id", "index", "row_id"):
        if c in test.columns:
            return c
    common = [c for c in test.columns if c in train.columns]
    for c in common:
        if test[c].is_unique and train[c].is_unique and re.search(r"id|key|№|number", c, flags=re.I):
            return c
    for c in common:
        if test[c].is_unique and train[c].is_unique and pd.api.types.is_integer_dtype(test[c]):
            return c
    return None


def _choose_target(train: pd.DataFrame, test: pd.DataFrame, dict_df: pd.DataFrame | None,
                   sample: pd.DataFrame | None, id_col: str | None) -> str | None:
    if dict_df is not None and "role" in dict_df.columns:
        tg = dict_df.loc[dict_df["role"].str.contains("target|label|таргет|цел", na=False), "feature"].tolist()
        for c in tg:
            if c in train.columns:
                return c
    only_train = [c for c in train.columns if c not in test.columns]
    if sample is not None and len(sample.columns) >= 2:
        for c in sample.columns[1:]:
            if c in only_train:
                return c
    if len(only_train) == 1:
        return only_train[0]
    if only_train:
        # предпочитаем имена, похожие на таргет
        for c in only_train:
            if re.search(r"target|label|class|y$|цел|отклик", c, flags=re.I):
                return c
        return only_train[-1]
    if sample is not None and len(sample.columns) >= 2 and sample.columns[1] in train.columns:
        return sample.columns[1]
    return None


def _llm_refine(spec: dict[str, Any], task_text: str, train_cols: list[str], test_cols: list[str],
                dict_df: pd.DataFrame | None, target_preview: str) -> dict[str, Any] | None:
    dict_txt = ""
    if dict_df is not None:
        dict_txt = dict_df.head(80).to_csv(index=False)[:4000]
    system = ("Ты опытный ML-инженер. По описанию задачи и структуре данных определи параметры ML-задачи. "
              "Верни JSON с ключами: task_type (regression|binary|multiclass), target (имя колонки), "
              "id (имя колонки), metric (rmse|mae|rmsle|mse|r2|macro_f1|weighted_f1|f1|accuracy|roc_auc|pr_auc|logloss), "
              "direction (min|max), notes (кратко, что важно учесть: дисбаланс, преобразование таргета, группы для валидации).")
    user = (f"ОПИСАНИЕ ЗАДАЧИ (task.md):\n{task_text[:6000]}\n\n"
            f"КОЛОНКИ train: {train_cols}\nКОЛОНКИ test: {test_cols}\n"
            f"СЛОВАРЬ ДАННЫХ:\n{dict_txt}\n\nТАРГЕТ (превью): {target_preview}\n\n"
            f"ЭВРИСТИЧЕСКАЯ ОЦЕНКА (проверь и поправь): {spec}")
    mock = {"task_type": spec["task_type"], "target": spec["target"], "id": spec["id"],
            "metric": spec["metric"], "direction": spec["direction"], "notes": "mock: согласен с эвристикой"}
    return llm.ask_json("task_spec", system, user, mock_answer=mock, max_tokens=600)


def build_spec(task_md: Path, train: pd.DataFrame, test: pd.DataFrame, files: dict[str, Path | None],
               task_text: str, sample: pd.DataFrame | None, dict_df: pd.DataFrame | None) -> TaskSpec:
    id_col = _choose_id(train, test, dict_df, sample)
    target_col = _choose_target(train, test, dict_df, sample, id_col)
    if target_col is None:
        raise RuntimeError("не удалось определить таргет")
    if id_col is None:
        LOG.warning("id-колонка не найдена — будет использован порядок строк test")
        id_col = ""
    metric_hit = _detect_metric(task_text)
    type_hint = _detect_type_hint(task_text)

    def reconcile(task_type: str, metric: str, direction: str) -> tuple[str, str]:
        cls_metrics = ("macro_f1", "weighted_f1", "f1", "accuracy", "roc_auc", "pr_auc", "logloss")
        reg_metrics = ("rmse", "mae", "mse", "rmsle", "mape", "r2")
        if task_type == REGRESSION and metric in cls_metrics:
            return "rmse", "min"
        if task_type != REGRESSION and metric in reg_metrics:
            return ("macro_f1", "max") if task_type == MULTICLASS else ("roc_auc", "max")
        return metric, direction
    dtype_hint = None
    if dict_df is not None and "dtype" in dict_df.columns:
        row = dict_df.loc[dict_df["feature"] == target_col]
        if len(row):
            dtype_hint = str(row["dtype"].iloc[0])
    task_type = _infer_type_from_target(train[target_col], dtype_hint, type_hint, metric_hit[0] if metric_hit else None)
    if metric_hit:
        metric, direction = metric_hit
        metric, direction = reconcile(task_type, metric, direction)
    else:
        metric, direction = {REGRESSION: ("rmse", "min"), BINARY: ("roc_auc", "max"),
                             MULTICLASS: ("macro_f1", "max")}[task_type]

    spec = {"task_type": task_type, "target": target_col, "id": id_col, "metric": metric, "direction": direction}
    source = "heuristic"
    preview = train[target_col].dropna().astype(str).head(5).tolist()
    preview_txt = f"уникальных={train[target_col].nunique()}, примеры={preview}, dtype={train[target_col].dtype}"
    ans = _llm_refine(spec, task_text, list(train.columns)[:80], list(test.columns)[:80], dict_df, preview_txt)
    notes = ""
    if ans:
        try:
            t = str(ans.get("target", target_col))
            if t in train.columns and t not in test.columns:
                target_col = t
            i = str(ans.get("id", id_col))
            if i in test.columns and (i in train.columns):
                id_col = i
            tt = str(ans.get("task_type", task_type)).lower()
            nun = train[target_col].nunique()
            if tt in (REGRESSION, BINARY, MULTICLASS):
                # LLM не может сделать бинарной задачу с >2 классами и т.п.
                if tt == BINARY and nun != 2:
                    tt = task_type
                if tt == REGRESSION and not pd.api.types.is_numeric_dtype(train[target_col]):
                    tt = task_type
                task_type = tt
            mt = str(ans.get("metric", metric)).lower().replace("-", "_").replace(" ", "_")
            known = {n for _, n, _ in METRIC_PATTERNS}
            if mt in known:
                metric = mt
                direction = next(d for _, n, d in METRIC_PATTERNS if n == mt)
            metric, direction = reconcile(task_type, metric, direction)
            notes = str(ans.get("notes", ""))[:500]
            source = "llm+heuristic"
        except Exception as e:  # noqa: BLE001
            LOG.warning("ответ LLM по спецификации отклонён: %s", e)

    classes = []
    if task_type in (BINARY, MULTICLASS):
        classes = sorted(train[target_col].dropna().unique().tolist(), key=lambda v: str(v))
    cat_hint = []
    if dict_df is not None and "dtype" in dict_df.columns:
        cat_hint = dict_df.loc[dict_df["dtype"].str.contains("cat|str|object|text", na=False), "feature"].tolist()
        cat_hint = [c for c in cat_hint if c in train.columns and c not in (target_col, id_col)]
    sub_target = sample.columns[1] if (sample is not None and len(sample.columns) >= 2) else target_col
    time_col = None
    try:
        from entity import detect_time_col

        feats = [c for c in train.columns if c not in (target_col, id_col) and c in test.columns]
        time_col = detect_time_col(train, test, feats)
        if time_col is None:
            from entity import derive_period_from_dates

            der = derive_period_from_dates(train, test, feats)
            if der is not None:
                # производная колонка периода добавляется в данные (как Year_Factor): валидация вперёд по времени,
                # история сущности по периодам, гипотеза drop_time
                train[PERIOD_COL], test[PERIOD_COL] = der[1], der[2]
                time_col = PERIOD_COL
    except Exception as e:  # noqa: BLE001
        LOG.warning("определение временной колонки не удалось: %s", e)
    spec_obj = TaskSpec(task_dir=task_md.parent.resolve(), train_path=files["train"], test_path=files["test"],
                        sample_path=files["sample"], dict_path=files["dict"], id_col=id_col, target_col=target_col,
                        task_type=task_type, metric=metric, direction=direction, sub_target_col=sub_target,
                        classes=classes, cat_cols_hint=cat_hint, notes=notes, source=source, time_col=time_col)
    LOG.info("спецификация: %s", spec_obj.describe())
    if notes:
        LOG.info("заметки LLM: %s", notes)
    return spec_obj
