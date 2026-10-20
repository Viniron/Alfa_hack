"""Схема валидации и метрики под тип задачи."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn import metrics as skm
from sklearn.model_selection import KFold, StratifiedKFold

from common import LOG
from task_parser import BINARY, MULTICLASS, REGRESSION, TaskSpec


def make_folds(spec: TaskSpec, y: np.ndarray, n_splits: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    n = len(y)
    if n < 2000:
        n_splits = min(n_splits, 5)
    if spec.is_classification():
        counts = pd.Series(y).value_counts()
        min_count = int(counts.min())
        if min_count < n_splits:
            n_splits = max(2, min_count) if min_count >= 2 else 2
            LOG.warning("редкий класс (%d объектов) — число фолдов снижено до %d", min_count, n_splits)
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        try:
            return list(skf.split(np.zeros(n), y))
        except ValueError as e:
            LOG.warning("StratifiedKFold не удался (%s) — KFold", e)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(kf.split(np.zeros(n)))


def score(spec: TaskSpec, y_true: np.ndarray, pred: np.ndarray) -> float:
    """pred: регрессия — (n,), классификация — вероятности (n, k) или метки (n,)."""
    m = spec.metric
    if spec.task_type == REGRESSION:
        y_true = np.asarray(y_true, dtype=float)
        pred = np.asarray(pred, dtype=float)
        if m == "rmse":
            return float(np.sqrt(np.mean((y_true - pred) ** 2)))
        if m == "mse":
            return float(np.mean((y_true - pred) ** 2))
        if m == "mae":
            return float(np.mean(np.abs(y_true - pred)))
        if m == "rmsle":
            return float(np.sqrt(np.mean((np.log1p(np.clip(y_true, 0, None)) - np.log1p(np.clip(pred, 0, None))) ** 2)))
        if m == "mape":
            denom = np.where(np.abs(y_true) < 1e-9, 1e-9, np.abs(y_true))
            return float(np.mean(np.abs(y_true - pred) / denom))
        if m == "r2":
            return float(skm.r2_score(y_true, pred))
        return float(np.sqrt(np.mean((y_true - pred) ** 2)))
    # классификация
    pred = np.asarray(pred)
    if pred.ndim == 2:
        proba = pred
        labels = proba.argmax(axis=1)
    else:
        proba = None
        labels = pred.astype(int)
    y_true = np.asarray(y_true).astype(int)
    if m == "macro_f1":
        return float(skm.f1_score(y_true, labels, average="macro"))
    if m == "weighted_f1":
        return float(skm.f1_score(y_true, labels, average="weighted"))
    if m == "f1":
        if spec.task_type == BINARY:
            return float(skm.f1_score(y_true, labels))
        return float(skm.f1_score(y_true, labels, average="macro"))
    if m == "accuracy":
        return float(skm.accuracy_score(y_true, labels))
    if m == "roc_auc":
        if proba is None:
            return float(skm.roc_auc_score(y_true, labels))
        if spec.task_type == BINARY:
            return float(skm.roc_auc_score(y_true, proba[:, 1]))
        return float(skm.roc_auc_score(y_true, proba, multi_class="ovr", average="macro"))
    if m == "pr_auc":
        if proba is None:
            return float(skm.average_precision_score(y_true, labels))
        return float(skm.average_precision_score(y_true, proba[:, 1] if spec.task_type == BINARY else proba))
    if m == "logloss":
        if proba is None:
            return 99.0
        return float(skm.log_loss(y_true, np.clip(proba, 1e-7, 1 - 1e-7), labels=list(range(proba.shape[1]))))
    return float(skm.f1_score(y_true, labels, average="macro"))


def is_better(spec: TaskSpec, new: float, old: float | None, min_rel_gain: float = 0.0) -> bool:
    if old is None or not np.isfinite(old):
        return np.isfinite(new)
    if not np.isfinite(new):
        return False
    if spec.direction == "min":
        return new < old * (1 - min_rel_gain)
    return new > old * (1 + min_rel_gain) if old > 0 else new > old


def labels_from_proba(proba: np.ndarray, class_weights: np.ndarray | None = None) -> np.ndarray:
    if class_weights is not None:
        return (proba * class_weights[None, :]).argmax(axis=1)
    return proba.argmax(axis=1)


def tune_class_weights(spec: TaskSpec, y_true: np.ndarray, proba: np.ndarray, n_rounds: int = 3) -> tuple[np.ndarray, float]:
    """Координатный подбор множителей вероятностей классов под метрику (macro F1 и т.п.) по OOF.
    Возвращает (веса, метрика с весами)."""
    k = proba.shape[1]
    w = np.ones(k)
    base = score(spec, y_true, labels_from_proba(proba, w))
    best = base
    grid = [0.3, 0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 3.0, 5.0]
    for _ in range(n_rounds):
        improved = False
        for j in range(k):
            cur = w[j]
            best_v = cur
            for g in grid:
                w[j] = cur * g
                s = score(spec, y_true, labels_from_proba(proba, w))
                if (spec.direction == "max" and s > best + 1e-6) or (spec.direction == "min" and s < best - 1e-6):
                    best, best_v, improved = s, w[j], True
            w[j] = best_v
        if not improved:
            break
    LOG.info("подбор весов классов: %.5f -> %.5f, w=%s", base, best, np.round(w, 2).tolist())
    return w, best
