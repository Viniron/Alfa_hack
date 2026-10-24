"""Схема валидации и метрики под тип задачи."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn import metrics as skm
from sklearn.model_selection import KFold, StratifiedKFold

from common import LOG
from task_parser import BINARY, MULTICLASS, REGRESSION, TaskSpec


def time_folds(periods: np.ndarray, max_val_periods: int = 3) -> list[tuple[np.ndarray, np.ndarray]]:
    """Валидация «вперёд по времени»: последние периоды по очереди становятся валидацией,
    обучение — на всех более ранних. Фолды с крошечной валидацией (<3% строк) пропускаются."""
    uniq = np.sort(np.unique(periods))
    n = len(periods)
    folds = []
    for pv in uniq[::-1]:
        if len(folds) >= max_val_periods:
            break
        va = np.flatnonzero(periods == pv)
        tr = np.flatnonzero(periods < pv)
        if len(va) < 0.03 * n or len(tr) < 0.2 * n:
            continue
        folds.append((tr, va))
    return folds


def make_folds(spec: TaskSpec, y: np.ndarray, n_splits: int = 5, seed: int = 42,
               periods: np.ndarray | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    n = len(y)
    if periods is not None:
        k = 2 if len(np.unique(periods)) < 8 else 3
        folds = time_folds(periods, max_val_periods=k)
        if folds:
            LOG.info("валидация вперёд по времени: %d фолдов, валидационные периоды %s",
                     len(folds), [float(np.unique(periods[va])[0]) for _, va in folds])
            return folds
        LOG.warning("временные фолды построить не удалось — обычная CV")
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
            folds = list(skf.split(np.zeros(n), y))
            # классы из 1 объекта: добавляем их в train каждого фолда, иначе бустинги падают на unseen labels
            cnt = pd.Series(y).map(counts).values
            rare = np.flatnonzero(cnt < 2)
            if len(rare):
                LOG.warning("классы из одного объекта (%d) добавлены в train всех фолдов", len(rare))
                folds = [(np.union1d(tr, rare), va) for tr, va in folds]
            return folds
        except ValueError as e:
            LOG.warning("StratifiedKFold не удался (%s) — KFold", e)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(kf.split(np.zeros(n)))


def score(spec: TaskSpec, y_true: np.ndarray, pred: np.ndarray, sample_weight: np.ndarray | None = None) -> float:
    """pred: регрессия — (n,), классификация — вероятности (n, k) или метки (n,).
    sample_weight — веса строк (например, «похожесть на тест» из adversarial validation)."""
    m = spec.metric
    w = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
    if spec.task_type == REGRESSION:
        y_true = np.asarray(y_true, dtype=float)
        pred = np.asarray(pred, dtype=float)

        def wmean(v: np.ndarray) -> float:
            return float(np.average(v, weights=w)) if w is not None else float(np.mean(v))

        if m == "rmse":
            return float(np.sqrt(wmean((y_true - pred) ** 2)))
        if m == "mse":
            return wmean((y_true - pred) ** 2)
        if m == "mae":
            return wmean(np.abs(y_true - pred))
        if m == "rmsle":
            return float(np.sqrt(wmean((np.log1p(np.clip(y_true, 0, None)) - np.log1p(np.clip(pred, 0, None))) ** 2)))
        if m == "mape":
            denom = np.where(np.abs(y_true) < 1e-9, 1e-9, np.abs(y_true))
            return wmean(np.abs(y_true - pred) / denom)
        if m == "r2":
            return float(skm.r2_score(y_true, pred, sample_weight=w))
        return float(np.sqrt(wmean((y_true - pred) ** 2)))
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
        return float(skm.f1_score(y_true, labels, average="macro", sample_weight=w))
    if m == "weighted_f1":
        return float(skm.f1_score(y_true, labels, average="weighted", sample_weight=w))
    if m == "f1":
        if spec.task_type == BINARY:
            return float(skm.f1_score(y_true, labels, sample_weight=w))
        return float(skm.f1_score(y_true, labels, average="macro", sample_weight=w))
    if m == "accuracy":
        return float(skm.accuracy_score(y_true, labels, sample_weight=w))
    if m == "roc_auc":
        if proba is None:
            return float(skm.roc_auc_score(y_true, labels, sample_weight=w))
        if spec.task_type == BINARY:
            return float(skm.roc_auc_score(y_true, proba[:, 1], sample_weight=w))
        present = [j for j in np.unique(y_true) if 0 < (y_true == j).sum() < len(y_true)]
        return float(np.mean([skm.roc_auc_score(y_true == j, proba[:, j], sample_weight=w) for j in present])) if present else 0.5
    if m == "pr_auc":
        if proba is None:
            return float(skm.average_precision_score(y_true, labels, sample_weight=w))
        if spec.task_type == BINARY:
            return float(skm.average_precision_score(y_true, proba[:, 1], sample_weight=w))
        present = [j for j in np.unique(y_true) if (y_true == j).any()]
        return float(np.mean([skm.average_precision_score(y_true == j, proba[:, j], sample_weight=w) for j in present])) if present else 0.0
    if m == "logloss":
        if proba is None:
            return 99.0
        return float(skm.log_loss(y_true, np.clip(proba, 1e-7, 1 - 1e-7), labels=list(range(proba.shape[1])), sample_weight=w))
    return float(skm.f1_score(y_true, labels, average="macro", sample_weight=w))


def estimate_test_priors(proba_test: np.ndarray, prior_train: np.ndarray, n_iter: int = 100) -> np.ndarray:
    """EM-оценка долей классов в тесте по предсказанным вероятностям (Saerens et al., 2002)."""
    p = np.clip(np.asarray(proba_test, dtype=float), 1e-9, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    prior_train = np.clip(np.asarray(prior_train, dtype=float), 1e-9, 1.0)
    pr = prior_train.copy()
    for _ in range(n_iter):
        w = p * (pr / prior_train)[None, :]
        w /= w.sum(axis=1, keepdims=True)
        new = w.mean(axis=0)
        if np.abs(new - pr).max() < 1e-7:
            pr = new
            break
        pr = new
    return pr


def adversarial_weights(X: pd.DataFrame, X_test: pd.DataFrame, n_jobs: int = 4, seed: int = 0,
                        max_rows: int = 150_000, clip: tuple[float, float] = (0.3, 3.0)
                        ) -> tuple[np.ndarray | None, float, list[str], np.ndarray | None]:
    """Adversarial validation: насколько тест отличается от train.
    Возвращает (веса train-строк для метрики, AUC, топ признаков сдвига, «сырые» веса без обрезки).
    Веса ∝ p(test|x)/(1-p), нормированы к медиане 1 и обрезаны в clip; None, если сдвига нет (AUC < 0.7)."""
    import lightgbm as lgb
    from sklearn.model_selection import StratifiedKFold

    n, m = len(X), len(X_test)
    rs = np.random.RandomState(seed)
    idx_tr = rs.choice(n, min(n, max_rows), replace=False) if n > max_rows else np.arange(n)
    idx_te = rs.choice(m, min(m, max_rows), replace=False) if m > max_rows else np.arange(m)
    XX = pd.concat([X.iloc[idx_tr], X_test.iloc[idx_te]], ignore_index=True)
    yy = np.r_[np.zeros(len(idx_tr)), np.ones(len(idx_te))]
    p = np.zeros(len(XX))
    imp = None
    for a, b in StratifiedKFold(3, shuffle=True, random_state=seed).split(XX, yy):
        clf = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.08, num_leaves=31, subsample=0.8, subsample_freq=1,
                                 colsample_bytree=0.8, verbose=-1, n_jobs=n_jobs, random_state=seed)
        clf.fit(XX.iloc[a], yy[a])
        p[b] = clf.predict_proba(XX.iloc[b])[:, 1]
        g = pd.Series(clf.booster_.feature_importance("gain"), index=XX.columns)
        imp = g if imp is None else imp + g
    auc = float(skm.roc_auc_score(yy, p))
    top = imp.sort_values(ascending=False).head(12).index.tolist() if imp is not None else []
    if auc < 0.7:
        return None, auc, top, None
    p_tr = np.clip(p[: len(idx_tr)], 1e-3, 1 - 1e-3)
    odds = p_tr / (1 - p_tr)
    odds = odds / np.median(odds)
    raw = np.ones(n)
    raw[idx_tr] = odds
    w = np.clip(raw, clip[0], clip[1])
    return w, auc, top, raw


def shift_feature_pruning(X: pd.DataFrame, X_test: pd.DataFrame, n_jobs: int = 4, seed: int = 0, auc_stop: float = 0.7,
                          max_drop: int | None = None, max_rows: int = 60_000, time_limit: float = 150.0,
                          min_gain: float = 0.05) -> tuple[list[str], list[float]]:
    """Жадно удаляет признаки, по которым тест сильнее всего отличается от train (по gain adversarial-модели),
    пока AUC не упадёт ниже auc_stop. Возвращает (удалённые признаки, AUC: до удаления и после каждого шага).
    Если даже после max_drop признаков AUC снизился меньше чем на min_gain — сдвиг не «сидит» в отдельных
    признаках (например, сдвиг долей классов), и список пуст."""
    import time

    deadline = time.time() + time_limit
    cols = list(X.columns)
    max_drop = max_drop or max(1, min(10, int(0.25 * len(cols))))
    _, auc, top, _ = adversarial_weights(X[cols], X_test[cols], n_jobs=n_jobs, seed=seed, max_rows=max_rows)
    dropped: list[str] = []
    aucs = [auc]
    while top and len(dropped) < max_drop and auc >= auc_stop and len(cols) > 2 and time.time() < deadline:
        f = top[0]
        cols.remove(f)
        dropped.append(f)
        _, auc, top, _ = adversarial_weights(X[cols], X_test[cols], n_jobs=n_jobs, seed=seed, max_rows=max_rows)
        aucs.append(auc)
    if dropped and aucs[0] - aucs[-1] < min_gain:
        return [], aucs
    return dropped, aucs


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


def tune_class_weights(spec: TaskSpec, y_true: np.ndarray, proba: np.ndarray, n_rounds: int = 3,
                       time_limit: float = 120.0, sample_weight: np.ndarray | None = None,
                       clip: tuple[float, float] | None = (1 / 3, 3.0)) -> tuple[np.ndarray, float]:
    """Координатный подбор множителей вероятностей классов под метрику (macro F1 и т.п.) по OOF.
    Возвращает (веса, метрика с весами). Ограничен по времени."""
    import time

    deadline = time.time() + time_limit
    k = proba.shape[1]
    w = np.ones(k)
    base = score(spec, y_true, labels_from_proba(proba, w), sample_weight)
    best = base
    grid = [0.3, 0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 3.0, 5.0]
    if k * len(y_true) > 5e6:
        grid = [0.5, 1.0, 2.0]
    for _ in range(n_rounds):
        improved = False
        for j in range(k):
            if time.time() > deadline:
                LOG.info("подбор весов классов остановлен по времени")
                break
            cur = w[j]
            best_v = cur
            for g in grid:
                w[j] = float(np.clip(cur * g, clip[0], clip[1])) if clip else float(cur * g)  # clip: множители не уходят в крайности
                s = score(spec, y_true, labels_from_proba(proba, w), sample_weight)
                if (spec.direction == "max" and s > best + 1e-6) or (spec.direction == "min" and s < best - 1e-6):
                    best, best_v, improved = s, w[j], True
            w[j] = best_v
        if not improved:
            break
    LOG.info("подбор весов классов: %.5f -> %.5f, w=%s", base, best, np.round(w, 2).tolist())
    return w, best
