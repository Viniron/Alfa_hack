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


def duplicate_groups(X: pd.DataFrame, min_share: float = 0.05) -> np.ndarray | None:
    """Группы точных повторов строк признаков (хэш строки). Если повторов меньше min_share — None.
    Нужны для CV: одинаковые строки с разными метками (UNSW-NB15: 38% повторов, 1458 групп с разными метками)
    при случайном разбиении попадают и в train, и в валидацию — CV завышается, а тюнинг и множители классов
    подгоняются под запоминание. В тесте таких совпадений с train обычно в разы меньше."""
    try:
        h = pd.util.hash_pandas_object(X, index=False).values
    except Exception:  # noqa: BLE001
        h = pd.util.hash_pandas_object(X.astype(str), index=False).values
    codes, inv = np.unique(h, return_inverse=True)
    share = 1.0 - len(codes) / max(1, len(h))
    LOG.info("дубликаты строк признаков: %.1f%% (%d уникальных из %d)", 100 * share, len(codes), len(h))
    if share < min_share:
        return None
    return inv.astype(np.int64)


def make_folds(spec: TaskSpec, y: np.ndarray, n_splits: int = 5, seed: int = 42,
               periods: np.ndarray | None = None, groups: np.ndarray | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """groups — группы дубликатов (duplicate_groups): одинаковые строки держатся в одном фолде."""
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
        cnt = pd.Series(y).map(counts).values
        rare = np.flatnonzero(cnt < 2)
        folds = None
        if groups is not None:
            try:
                from sklearn.model_selection import StratifiedGroupKFold

                sgk = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
                folds = list(sgk.split(np.zeros(n), y, groups))
                LOG.info("валидация по группам дубликатов (StratifiedGroupKFold, %d фолдов)", n_splits)
            except Exception as e:  # noqa: BLE001
                LOG.warning("StratifiedGroupKFold не удался (%s) — StratifiedKFold", e)
                folds = None
        if folds is None:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            try:
                folds = list(skf.split(np.zeros(n), y))
            except ValueError as e:
                LOG.warning("StratifiedKFold не удался (%s) — KFold", e)
        if folds is not None:
            # классы из 1 объекта: добавляем их в train каждого фолда, иначе бустинги падают на unseen labels
            if len(rare):
                LOG.warning("классы из одного объекта (%d) добавлены в train всех фолдов", len(rare))
                folds = [(np.union1d(tr, rare), va) for tr, va in folds]
            return folds
    if groups is not None:
        try:
            from sklearn.model_selection import GroupKFold

            # GroupKFold детерминирован по размеру групп; перемешиваем номера групп, чтобы разбиение было случайным
            rs = np.random.RandomState(seed)
            perm = rs.permutation(int(groups.max()) + 1)
            folds = list(GroupKFold(n_splits=n_splits).split(np.zeros(n), groups=perm[groups]))
            LOG.info("валидация по группам дубликатов (GroupKFold, %d фолдов)", n_splits)
            return folds
        except Exception as e:  # noqa: BLE001
            LOG.warning("GroupKFold не удался (%s) — KFold", e)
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
        if m == "smape":
            denom = np.abs(y_true) + np.abs(pred)
            return wmean(np.where(denom < 1e-12, 0.0, 2.0 * np.abs(y_true - pred) / np.where(denom < 1e-12, 1.0, denom)))
        if m == "wape":
            ww = np.ones_like(y_true) if w is None else w
            return float((ww * np.abs(y_true - pred)).sum() / max(1e-12, (ww * np.abs(y_true)).sum()))
        if m == "medae":
            return float(np.median(np.abs(y_true - pred)))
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
    if m == "balanced_accuracy":
        return float(skm.balanced_accuracy_score(y_true, labels, sample_weight=w))
    if m == "micro_f1":
        return float(skm.f1_score(y_true, labels, average="micro", sample_weight=w))
    if m == "precision_macro":
        return float(skm.precision_score(y_true, labels, average="macro", sample_weight=w, zero_division=0))
    if m == "recall_macro":
        return float(skm.recall_score(y_true, labels, average="macro", sample_weight=w, zero_division=0))
    if m == "mcc":
        return float(skm.matthews_corrcoef(y_true, labels, sample_weight=w))
    if m == "qwk":
        return float(skm.cohen_kappa_score(y_true, labels, weights="quadratic", sample_weight=w))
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
                        max_rows: int = 150_000, clip: tuple[float, float] = (0.1, 10.0), min_ess: float = 0.3,
                        normalize: str = "mean") -> tuple[np.ndarray | None, float, list[str], np.ndarray | None]:
    """Adversarial validation: насколько тест отличается от train.
    Возвращает (веса train-строк для метрики, AUC, топ признаков сдвига, «сырые» веса без обрезки).
    Веса ∝ p(test|x)/(1-p) — оценка плотностного отношения test/train (importance weighting): метрика с такими
    весами — несмещённая оценка качества на тесте при сдвиге признаков. Нормированы к среднему 1, обрезаны в clip
    и сглажены, если эффективная выборка меньше min_ess·n; None, если сдвига нет (AUC < 0.7).
    v11: до этого веса нормировались к медиане и обрезались в (0.3, 3) — слишком мягко: на задаче с AUC 0.88
    гипотезы устойчивости к сдвигу отвергались, хотя на «похожих на тест» строках давали +0.03..0.05 Macro F1."""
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
    odds = odds / (np.median(odds) if normalize == "median" else np.mean(odds))
    raw = np.ones(n)
    raw[idx_tr] = odds
    w = np.clip(raw, clip[0], clip[1])
    if normalize != "median":
        w = soften_weights(w, min_ess=min_ess)
    return w, auc, top, raw


def row_group_ids(X: pd.DataFrame) -> np.ndarray:
    """Код группы точных повторов для каждой строки (хэш строки признаков) — всегда, без порога доли повторов."""
    try:
        h = pd.util.hash_pandas_object(X, index=False).values
    except Exception:  # noqa: BLE001
        h = pd.util.hash_pandas_object(X.astype(str), index=False).values
    _, inv = np.unique(h, return_inverse=True)
    return inv


def split_duplicate_groups(proba: np.ndarray, groups: np.ndarray, min_size: int = 3, min_p: float = 0.15,
                           power: float = 1.0, class_weights: np.ndarray | None = None) -> np.ndarray:
    """Метки для метрик по меткам (Macro F1): блок одинаковых строк признаков делится между классами
    пропорционально средней вероятности блока, а не целиком отдаётся argmax.
    Одинаковые строки с разными метками (UNSW-NB15: DoS/Exploits/Backdoor/Analysis неотличимы по признакам) —
    argmax отдаёт весь блок одному классу, и полнота остальных классов на этом блоке равна нулю. Для Macro F1
    (не разлагается по строкам) ожидаемо лучше раздать блок в долях вероятностей: классы с p < min_p не получают
    ничего, power > 1 заостряет доли. Строки внутри блока неразличимы, поэтому порядок раздачи произвольный.
    Проверено на OOF задачи 2 по половинам групп: +0.011..0.012 Macro F1 (DoS 0.22 → 0.36)."""
    p = np.asarray(proba, dtype=float)
    if class_weights is not None:
        p = p * np.asarray(class_weights, dtype=float)[None, :]
    pred = p.argmax(axis=1).copy()
    groups = np.asarray(groups)
    order = np.argsort(groups, kind="stable")
    gs = groups[order]
    bounds = np.flatnonzero(np.diff(gs)) + 1
    starts, ends = np.r_[0, bounds], np.r_[bounds, len(gs)]
    k = p.shape[1]
    for st, en in zip(starts, ends):
        n = en - st
        if n < min_size:
            continue
        idx = order[st:en]
        q = p[idx].mean(axis=0)
        q = q / max(float(q.sum()), 1e-12)
        q = np.where(q >= min_p, q, 0.0) ** power
        if q.sum() <= 0:
            continue
        q = q / q.sum()
        cnt = np.floor(q * n).astype(int)
        rem = n - int(cnt.sum())
        if rem > 0:
            frac = q * n - cnt
            cnt[np.argsort(-frac)[:rem]] += 1
        pred[idx] = np.repeat(np.arange(k), cnt)
    return pred


def tune_group_split(spec: TaskSpec, y_true: np.ndarray, proba: np.ndarray, groups: np.ndarray,
                     sample_weight: np.ndarray | None = None, class_weights: np.ndarray | None = None,
                     time_limit: float = 240.0) -> tuple[tuple[int, float, float] | None, float, float, list[float]]:
    """Подбор параметров деления блоков дубликатов (min_size, min_p, power) по OOF с перекрёстной проверкой:
    группы случайно делятся на две половины, параметры выбираются на одной и проверяются на другой.
    Принимается, если выигрыш на обеих «чужих» половинах > 0 и общий выигрыш > 0.
    Возвращает (параметры или None, метрика с делением, общий выигрыш, выигрыши на чужих половинах)."""
    import time

    sign = 1.0 if spec.direction == "max" else -1.0
    y_true = np.asarray(y_true)
    groups = np.asarray(groups)
    w_all = None if sample_weight is None else np.asarray(sample_weight, dtype=float)

    def sc(mask: np.ndarray, labels: np.ndarray) -> float:
        return score(spec, y_true[mask], labels[mask], None if w_all is None else w_all[mask])

    full = np.ones(len(y_true), dtype=bool)
    base_lab = labels_from_proba(proba, class_weights)
    base = {"all": sc(full, base_lab)}
    rs = np.random.RandomState(0)
    half = rs.rand(int(groups.max()) + 1) < 0.5
    A = half[groups]
    B = ~A
    base["A"], base["B"] = sc(A, base_lab), sc(B, base_lab)
    grid = [(ms, mp, pw) for ms in (2, 3, 5, 10) for mp in (0.05, 0.1, 0.15, 0.25) for pw in (1.0, 1.5, 2.0)]
    res: dict[tuple[int, float, float], tuple[float, float, float]] = {}
    t0 = time.time()
    for prm in grid:
        if time.time() - t0 > time_limit:
            LOG.warning("деление блоков: лимит времени, проверено %d из %d сочетаний", len(res), len(grid))
            break
        lab = split_duplicate_groups(proba, groups, *prm, class_weights=class_weights)
        res[prm] = (sc(full, lab), sc(A, lab), sc(B, lab))
    if not res:
        return None, base["all"], 0.0, []
    best_all = max(res, key=lambda k: sign * res[k][0])
    gain_all = sign * (res[best_all][0] - base["all"])
    best_a = max(res, key=lambda k: sign * res[k][1])  # выбрано на A → проверяем на B
    best_b = max(res, key=lambda k: sign * res[k][2])  # выбрано на B → проверяем на A
    cross = [sign * (res[best_a][2] - base["B"]), sign * (res[best_b][1] - base["A"])]
    LOG.info("деление блоков дубликатов: лучшее %s, выигрыш %+.5f; перекрёстно %s (параметры по половинам %s / %s)",
             best_all, gain_all, [round(g, 5) for g in cross], best_a, best_b)
    if gain_all > 0 and min(cross) > 0:
        return best_all, res[best_all][0], gain_all, cross
    return None, base["all"], gain_all, cross


def effective_sample_share(w: np.ndarray) -> float:
    """Доля эффективного размера выборки при весах w: (Σw)² / (n·Σw²). 1 — веса равные."""
    w = np.asarray(w, dtype=float)
    return float(w.sum() ** 2 / (len(w) * np.sum(w ** 2))) if len(w) and np.sum(w ** 2) > 0 else 1.0


def soften_weights(w: np.ndarray, min_ess: float = 0.3) -> np.ndarray:
    """Если веса слишком «острые» (эффективная выборка меньше min_ess от n — метрика шумная),
    сглаживает их степенью alpha < 1 (двоичный поиск), сохраняя порядок. Нормирует к среднему 1."""
    w = np.asarray(w, dtype=float)
    w = w / w.mean()
    if effective_sample_share(w) >= min_ess:
        return w
    lo, hi = 0.0, 1.0
    for _ in range(20):
        mid = 0.5 * (lo + hi)
        if effective_sample_share(w ** mid) >= min_ess:
            lo = mid
        else:
            hi = mid
    out = w ** lo
    return out / out.mean()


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


def tune_class_weights_cv(spec: TaskSpec, y_true: np.ndarray, proba: np.ndarray, fold_id: np.ndarray,
                          sample_weight: np.ndarray | None = None, clip: tuple[float, float] | None = (1 / 3, 3.0),
                          time_limit: float = 240.0) -> tuple[np.ndarray | None, float, float]:
    """Множители классов с перекрёстной проверкой: подбор на одной половине OOF (по фолдам), проверка на другой,
    и наоборот. Возвращает (веса для применения или None, метрика с весами на всём OOF, перекрёстный выигрыш).
    Полные множители применяются, если выигрыш подтверждён на чужой половине; иначе пробуется «половинная»
    версия sqrt(w) (ближе к 1); если и она не подтверждается — множители не применяются (винерс-курс подбора
    по 10 классам × сетка легко даёт +0.01 на OOF, которых нет на тесте)."""
    import time

    t0 = time.time()
    uniq = np.unique(fold_id)
    if len(uniq) < 2:
        w, s = tune_class_weights(spec, y_true, proba, sample_weight=sample_weight, clip=clip, time_limit=time_limit)
        return w, s, 0.0
    half_a = np.isin(fold_id, uniq[::2])
    halves = [(half_a, ~half_a), (~half_a, half_a)]
    sign = 1.0 if spec.direction == "max" else -1.0
    gains = {"full": [], "sqrt": []}
    per_half = max(30.0, time_limit / 4)
    for fit_m, eval_m in halves:
        sw_fit = None if sample_weight is None else sample_weight[fit_m]
        sw_ev = None if sample_weight is None else sample_weight[eval_m]
        w_fit, _ = tune_class_weights(spec, y_true[fit_m], proba[fit_m], sample_weight=sw_fit, clip=clip, time_limit=per_half)
        base = score(spec, y_true[eval_m], labels_from_proba(proba[eval_m]), sw_ev)
        for kind, ww in (("full", w_fit), ("sqrt", np.sqrt(w_fit))):
            s = score(spec, y_true[eval_m], labels_from_proba(proba[eval_m], ww), sw_ev)
            gains[kind].append(sign * (s - base))
    w_all, s_all = tune_class_weights(spec, y_true, proba, sample_weight=sample_weight, clip=clip,
                                      time_limit=max(30.0, time_limit - (time.time() - t0)))
    g_full, g_sqrt = float(np.mean(gains["full"])), float(np.mean(gains["sqrt"]))
    LOG.info("перекрёстная проверка множителей классов: выигрыш полных %+.5f, половинных %+.5f (по половинам %s / %s)",
             g_full, g_sqrt, [round(g, 4) for g in gains["full"]], [round(g, 4) for g in gains["sqrt"]])
    base_all = score(spec, y_true, labels_from_proba(proba), sample_weight)
    if g_full > 0 and min(gains["full"]) > -0.5 * g_full:
        return w_all, s_all, g_full
    if g_sqrt > 0 and min(gains["sqrt"]) > -0.5 * g_sqrt:
        w_half = np.sqrt(w_all)
        s_half = score(spec, y_true, labels_from_proba(proba, w_half), sample_weight)
        LOG.info("полные множители не подтвердились — применяю половинные: %.5f -> %.5f", base_all, s_half)
        return w_half, s_half, g_sqrt
    LOG.info("множители классов не подтвердились перекрёстной проверкой — не применяются")
    return None, base_all, max(g_full, g_sqrt)
