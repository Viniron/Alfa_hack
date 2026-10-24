"""Обёртки моделей (LightGBM, CatBoost, XGBoost) с единым CV-интерфейсом.

run_cv(...) возвращает OOF-предсказания, усреднённые по фолдам предсказания теста и метрику.
Все модели обучаются с ранней остановкой по валидационному фолду и контролем времени.
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from common import LOG, mem_info
from task_parser import REGRESSION, TaskSpec
from validation import score

warnings.filterwarnings("ignore")


class ExperimentTimeout(Exception):
    pass


@dataclass
class CVResult:
    name: str
    oof: np.ndarray
    test_pred: np.ndarray
    fold_scores: list[float]
    score: float
    elapsed: float
    importances: pd.Series | None = None
    config: dict[str, Any] = field(default_factory=dict)
    n_folds_done: int = 0


# ------------------------------------------------------------------ таргет
class TargetTransform:
    def __init__(self, kind: str = "none"):
        self.kind = kind

    def fit(self, y: np.ndarray) -> "TargetTransform":
        if self.kind == "log1p" and np.nanmin(y) < 0:
            self.shift = -float(np.nanmin(y))
        else:
            self.shift = 0.0
        return self

    def forward(self, y: np.ndarray) -> np.ndarray:
        if self.kind == "log1p":
            return np.log1p(np.clip(y + self.shift, 0, None))
        if self.kind == "sqrt":
            return np.sqrt(np.clip(y + self.shift, 0, None))
        return y

    def inverse(self, z: np.ndarray) -> np.ndarray:
        if self.kind == "log1p":
            return np.expm1(np.clip(z, -20, 50)) - self.shift
        if self.kind == "sqrt":
            return np.square(z) - self.shift
        return z


def class_sample_weight(y: np.ndarray, mode: str | None, n_classes: int) -> np.ndarray | None:
    if not mode or mode == "none":
        return None
    counts = np.bincount(y, minlength=n_classes).astype(float)
    counts[counts == 0] = 1
    w = len(y) / (n_classes * counts)
    if mode == "sqrt":
        w = np.sqrt(w)
    elif mode == "log":
        w = 1 + np.log(w.clip(1, None))
    return w[y]


# ------------------------------------------------------------------ модели
L1_METRICS = ("mae", "medae", "wape", "smape")


def default_objective(spec: TaskSpec, lib: str) -> str:
    """Функция потерь под метрику: MAE-подобные → L1, MAPE → MAPE (у XGBoost — L1), иначе квадратичная."""
    if spec.metric in L1_METRICS:
        return {"lgb": "regression_l1", "xgb": "reg:absoluteerror", "cb": "MAE"}[lib]
    if spec.metric == "mape":
        return {"lgb": "mape", "xgb": "reg:absoluteerror", "cb": "MAPE"}[lib]
    return {"lgb": "regression", "xgb": "reg:squarederror", "cb": "RMSE"}[lib]


def _lgb_params(spec: TaskSpec, params: dict[str, Any], n_jobs: int, seed: int, n_classes: int) -> dict[str, Any]:
    p = dict(n_estimators=params.get("n_estimators", 3000), learning_rate=params.get("learning_rate", 0.05),
             num_leaves=params.get("num_leaves", 63), min_child_samples=params.get("min_child_samples", 20),
             subsample=params.get("subsample", 0.8), subsample_freq=1, colsample_bytree=params.get("colsample_bytree", 0.8),
             reg_lambda=params.get("reg_lambda", 1.0), reg_alpha=params.get("reg_alpha", 0.0),
             max_bin=params.get("max_bin", 255), n_jobs=n_jobs, random_state=seed, verbose=-1,
             cat_smooth=params.get("cat_smooth", 10), max_cat_to_onehot=4)
    if "min_split_gain" in params:
        p["min_split_gain"] = params["min_split_gain"]
    if spec.task_type == REGRESSION:
        p["objective"] = params.get("objective") or default_objective(spec, "lgb")
        if p["objective"] == "huber" and params.get("huber_delta"):
            p["alpha"] = float(params["huber_delta"])
    elif n_classes == 2:
        p["objective"] = "binary"
    else:
        p["objective"] = "multiclass"
        p["num_class"] = n_classes
    return p


def _fit_lgb(spec, Xtr, ytr, Xva, yva, wtr, params, n_jobs, seed, n_classes, deadline):
    import lightgbm as lgb

    p = _lgb_params(spec, params, n_jobs, seed, n_classes)
    Model = lgb.LGBMRegressor if spec.task_type == REGRESSION else lgb.LGBMClassifier
    model = Model(**p)
    es = params.get("early_stopping", 100)

    def time_cb(env):
        if time.time() > deadline:
            raise lgb.callback.EarlyStopException(env.iteration, env.evaluation_result_list)

    time_cb.order = 30  # lightgbm сортирует callbacks по атрибуту order
    callbacks = [time_cb] if params.get("no_es") else [lgb.early_stopping(es, verbose=False), time_cb]
    model.fit(Xtr, ytr, sample_weight=wtr, eval_set=[(Xva, yva)], callbacks=callbacks,
              categorical_feature=[c for c in Xtr.columns if isinstance(Xtr[c].dtype, pd.CategoricalDtype)] or "auto")
    imp = pd.Series(model.booster_.feature_importance("gain"), index=Xtr.columns)
    model._best_iter = int(model.best_iteration_ or model.n_estimators_)
    return model, imp


def _to_cb_frame(X: pd.DataFrame, cat_cols: list[str]) -> pd.DataFrame:
    if not cat_cols:
        return X
    X = X.copy()
    for c in cat_cols:
        X[c] = X[c].astype(str)
    return X


def _fit_cb(spec, Xtr, ytr, Xva, yva, wtr, params, n_jobs, seed, n_classes, deadline):
    from catboost import CatBoostClassifier, CatBoostRegressor, Pool

    cat_cols = [c for c in Xtr.columns if isinstance(Xtr[c].dtype, pd.CategoricalDtype)]
    Xtr_, Xva_ = _to_cb_frame(Xtr, cat_cols), _to_cb_frame(Xva, cat_cols)
    budget = max(30.0, deadline - time.time())
    p = dict(iterations=params.get("n_estimators", 3000), learning_rate=params.get("learning_rate", 0.05),
             depth=params.get("depth", 6), l2_leaf_reg=params.get("l2_leaf_reg", 3.0),
             random_seed=seed, thread_count=n_jobs, verbose=False, allow_writing_files=False,
             od_type="Iter", od_wait=params.get("early_stopping", 100),
             border_count=params.get("border_count", 128 if n_classes <= 2 else 64),
             max_ctr_complexity=params.get("max_ctr_complexity", 2), boosting_type="Plain")
    if params.get("bootstrap_type"):
        p["bootstrap_type"] = params["bootstrap_type"]
    if spec.task_type == REGRESSION:
        loss = params.get("loss_function") or default_objective(spec, "cb")
        if loss == "Huber":
            loss = f"Huber:delta={float(params.get('huber_delta', 1.0)):.6g}"
        p["loss_function"] = loss
        model = CatBoostRegressor(**p)
    else:
        p["loss_function"] = "Logloss" if n_classes == 2 else "MultiClass"
        model = CatBoostClassifier(**p)
    # CatBoost не умеет останавливаться по времени → ограничиваем итерации оценкой скорости
    pool_tr = Pool(Xtr_, ytr, cat_features=cat_cols, weight=wtr)
    pool_va = Pool(Xva_, yva, cat_features=cat_cols)
    if params.get("no_es"):
        # refit с фиксированным числом итераций (известно из CV): без пробы скорости и ранней остановки
        p.pop("od_type", None)
        p.pop("od_wait", None)
        model = type(model)(**p)
        model.fit(pool_tr, eval_set=pool_va, use_best_model=False)
        imp = pd.Series(model.get_feature_importance(), index=Xtr.columns)
        model._best_iter = int(model.tree_count_)
        return model, imp
    # пробный замер скорости: 30 итераций
    probe = type(model)(**{**p, "iterations": 30})
    t0 = time.time()
    probe.fit(pool_tr, eval_set=pool_va)
    per_iter = (time.time() - t0) / 30.0
    del probe
    max_iter = int(max(100, min(p["iterations"], budget / max(per_iter, 1e-4) * 0.9)))
    if params.get("no_es"):
        p.pop("od_type", None)
        p.pop("od_wait", None)
    if max_iter < params.get("min_iterations", 120):
        raise ExperimentTimeout(f"catboost слишком медленный: {per_iter:.2f} с/итер, влезает {max_iter} итераций")
    if max_iter < p["iterations"]:
        # мало итераций влезает — компенсируем learning rate (цель ~1500 итераций эквивалента)
        lr_new = float(min(0.3, max(p["learning_rate"], p["learning_rate"] * 1500.0 / max_iter)))
        LOG.info("catboost: итерации ограничены %d (%.3f с/итер, бюджет %.0f с), lr %.3f -> %.3f",
                 max_iter, per_iter, budget, p["learning_rate"], lr_new)
        p["learning_rate"] = lr_new
    p["iterations"] = max_iter
    model = type(model)(**p)
    model.fit(pool_tr, eval_set=pool_va, use_best_model=not params.get("no_es"))
    imp = pd.Series(model.get_feature_importance(), index=Xtr.columns)
    try:
        model._best_iter = int(model.get_best_iteration() or model.tree_count_)
    except Exception:  # noqa: BLE001
        model._best_iter = int(model.tree_count_)
    return model, imp


def _fit_xgb(spec, Xtr, ytr, Xva, yva, wtr, params, n_jobs, seed, n_classes, deadline):
    import xgboost as xgb

    p = dict(n_estimators=params.get("n_estimators", 3000), learning_rate=params.get("learning_rate", 0.05),
             max_depth=params.get("max_depth", 7), subsample=params.get("subsample", 0.8),
             colsample_bytree=params.get("colsample_bytree", 0.8), min_child_weight=params.get("min_child_weight", 1),
             reg_lambda=params.get("reg_lambda", 1.0), reg_alpha=params.get("reg_alpha", 0.0),
             tree_method="hist", enable_categorical=True, max_cat_to_onehot=4, n_jobs=n_jobs, random_state=seed,
             early_stopping_rounds=None if params.get("no_es") else params.get("early_stopping", 100), verbosity=0)
    if spec.task_type == REGRESSION:
        p["objective"] = params.get("objective") or default_objective(spec, "xgb")
        if p["objective"] == "reg:pseudohubererror" and params.get("huber_delta"):
            p["huber_slope"] = float(params["huber_delta"])
        model = xgb.XGBRegressor(**p)
    elif n_classes == 2:
        p["objective"] = "binary:logistic"
        model = xgb.XGBClassifier(**p)
    else:
        p["objective"] = "multi:softprob"
        p["num_class"] = n_classes
        model = xgb.XGBClassifier(**p)

    class TimeCB(xgb.callback.TrainingCallback):
        def after_iteration(self, model, epoch, evals_log):
            return time.time() > deadline

    model.set_params(callbacks=[TimeCB()])
    model.fit(Xtr, ytr, sample_weight=wtr, eval_set=[(Xva, yva)], verbose=False)
    try:
        model._best_iter = int(model.best_iteration) + 1
    except Exception:  # noqa: BLE001
        model._best_iter = int(p["n_estimators"])
    try:
        bst = model.get_booster()
        gain = bst.get_score(importance_type="gain")
        imp = pd.Series({c: gain.get(c, 0.0) for c in Xtr.columns})
    except Exception:  # noqa: BLE001
        imp = None
    return model, imp


def _fit_sklearn(spec, Xtr, ytr, Xva, yva, wtr, params, n_jobs, seed, n_classes, deadline):
    """Простая линейная/логистическая модель на числовых признаках (резерв/разнообразие для блендинга)."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    num_cols = [c for c in Xtr.columns if not isinstance(Xtr[c].dtype, pd.CategoricalDtype)]
    cat_cols = [c for c in Xtr.columns if isinstance(Xtr[c].dtype, pd.CategoricalDtype)]

    def prep(X):
        parts = [X[num_cols].astype("float32").replace([np.inf, -np.inf], np.nan)]
        for c in cat_cols:
            parts.append(X[c].cat.codes.astype("float32").rename(c))
        return pd.concat(parts, axis=1)

    if spec.task_type == REGRESSION:
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=params.get("alpha", 1.0)))
    else:
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(max_iter=300, C=params.get("C", 1.0), n_jobs=n_jobs))
    model.fit(prep(Xtr), ytr, **({"logisticregression__sample_weight": wtr} if (wtr is not None and spec.task_type != REGRESSION) else {}))

    class Wrapper:
        def predict(self, X):
            return model.predict(prep(X))

        def predict_proba(self, X):
            return model.predict_proba(prep(X))

        classes_ = getattr(model, "classes_", None)

    w = Wrapper()
    if spec.task_type != REGRESSION:
        w.classes_ = model.steps[-1][1].classes_
    return w, None


def _fit_et(spec, Xtr, ytr, Xva, yva, wtr, params, n_jobs, seed, n_classes, deadline):
    """ExtraTrees (случайные пороги): модель другого типа для разнообразия бленда. Пропуски → медиана train-части,
    категории → коды. Деревья растут пачками, пока укладываемся в лимит времени."""
    from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

    num_cols = [c for c in Xtr.columns if not isinstance(Xtr[c].dtype, pd.CategoricalDtype)]
    cat_cols = [c for c in Xtr.columns if isinstance(Xtr[c].dtype, pd.CategoricalDtype)]
    med = Xtr[num_cols].astype("float32").replace([np.inf, -np.inf], np.nan).median() if num_cols else None

    def prep(X: pd.DataFrame) -> np.ndarray:
        parts = []
        if num_cols:
            parts.append(X[num_cols].astype("float32").replace([np.inf, -np.inf], np.nan).fillna(med).fillna(0.0).values)
        for c in cat_cols:
            parts.append(X[c].cat.codes.astype("float32").values[:, None])
        return np.hstack(parts) if parts else np.zeros((len(X), 1), dtype="float32")

    total = int(params.get("n_estimators", 300))
    is_reg = spec.task_type == REGRESSION
    kw = dict(max_features=params.get("max_features", 1.0 if is_reg else "sqrt"),
              min_samples_leaf=params.get("min_samples_leaf", 2),
              max_leaf_nodes=params.get("max_leaf_nodes", 20000 if n_classes <= 5 else 8000),
              n_jobs=n_jobs, random_state=seed, warm_start=True, n_estimators=0)
    model = ExtraTreesRegressor(**kw) if is_reg else ExtraTreesClassifier(**kw)
    Mtr = prep(Xtr)
    step = max(8, n_jobs)
    done = 0
    t0 = time.time()
    while done < total:
        nxt = min(total, done + step)
        model.set_params(n_estimators=nxt)
        model.fit(Mtr, ytr, sample_weight=wtr)
        done = nxt
        per_tree = (time.time() - t0) / max(1, done)
        if time.time() + per_tree * step > deadline:
            break
    model._best_iter = done
    cols = list(num_cols) + list(cat_cols)
    imp = pd.Series(model.feature_importances_, index=cols) if len(cols) == len(model.feature_importances_) else None

    class Wrapper:
        _best_iter = done
        classes_ = getattr(model, "classes_", None)

        def predict(self, X):
            return model.predict(prep(X))

        def predict_proba(self, X):
            return model.predict_proba(prep(X))

    return Wrapper(), imp


FITTERS = {"lgb": _fit_lgb, "cb": _fit_cb, "xgb": _fit_xgb, "linear": _fit_sklearn, "et": _fit_et}


def _predict(model, X: pd.DataFrame, spec: TaskSpec, n_classes: int, model_name: str) -> np.ndarray:
    if model_name == "cb":
        cat_cols = [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)]
        X = _to_cb_frame(X, cat_cols)
    if spec.task_type == REGRESSION:
        return np.asarray(model.predict(X), dtype=float).ravel()
    proba = np.asarray(model.predict_proba(X), dtype=float)
    if proba.ndim == 1:
        proba = np.c_[1 - proba, proba]
    classes = getattr(model, "classes_", None)
    if classes is not None and len(classes) != n_classes:
        full = np.zeros((len(X), n_classes))
        for j, c in enumerate(np.asarray(classes).astype(int)):
            full[:, c] = proba[:, j]
        proba = full
    return proba


# ------------------------------------------------------------------ CV
def _with_extra(X: pd.DataFrame, extra: pd.DataFrame | None) -> pd.DataFrame:
    if extra is None:
        return X
    extra = extra.copy()
    extra.index = X.index
    return pd.concat([X, extra], axis=1)


def oof_mask(oof: np.ndarray) -> np.ndarray:
    return ~np.isnan(oof if oof.ndim == 1 else oof[:, 0])


def masked_score(spec: TaskSpec, y: np.ndarray, oof: np.ndarray, sample_weight: np.ndarray | None = None) -> float:
    m = oof_mask(oof)
    if not m.any():
        return float("nan")
    return score(spec, y[m], oof[m], None if sample_weight is None else sample_weight[m])


def run_cv(name: str, model_name: str, params: dict[str, Any], X: pd.DataFrame, y: np.ndarray,
           X_test: pd.DataFrame, folds: list[tuple[np.ndarray, np.ndarray]], spec: TaskSpec,
           target_tf: str = "none", class_weight: str | None = None, time_limit: float = 600.0,
           n_jobs: int = 4, seed: int = 42, n_classes: int = 1, extra_fn=None, refit_full: bool = False,
           score_weight: np.ndarray | None = None, row_weight: np.ndarray | None = None,
           offset: tuple[np.ndarray, np.ndarray] | None = None) -> CVResult:
    """extra_fn(tr_idx, va_idx) -> (extra_tr, extra_va, extra_test): фолд-зависимые признаки (история сущности).
    row_weight: веса строк train при обучении (например, «похожесть на тест»); умножаются на веса классов.
    offset: (off_train, off_test) — регрессия на остаток y - off (например, последнее значение таргета сущности);
    предсказание = модель + off. При offset преобразование таргета не применяется.
    refit_full: после CV обучить модель на всём train (итераций = среднее лучших по фолдам) и предсказать тест ею,
    а не средним по фолдам — нужно, когда валидация «вперёд по времени» и последние периоды важнее всего."""
    t_start = time.time()
    deadline_total = t_start + time_limit
    n = len(X)
    off_tr = off_te = None
    if offset is not None and spec.task_type == REGRESSION:
        off_tr, off_te = (np.asarray(offset[0], dtype=float), np.asarray(offset[1], dtype=float))
        target_tf = "none"
    tf = TargetTransform(target_tf).fit(y) if spec.task_type == REGRESSION else None
    if spec.task_type == REGRESSION:
        oof = np.full(n, np.nan)
        test_pred = np.zeros(len(X_test))
    else:
        oof = np.full((n, n_classes), np.nan)
        test_pred = np.zeros((len(X_test), n_classes))
    fold_scores: list[float] = []
    imps: list[pd.Series] = []
    fitter = FITTERS[model_name]
    y_fit = tf.forward(y.astype(float)) if tf else y
    if off_tr is not None:
        y_fit = y.astype(float) - off_tr
    params = dict(params)
    if spec.task_type == REGRESSION and "huber_delta" not in params and (
            params.get("objective") in ("huber", "reg:pseudohubererror") or params.get("loss_function") == "Huber"):
        # порог Huber в шкале обучения (после преобразования таргета): ~0.8 σ — хвосты гасятся, центр как у L2
        params["huber_delta"] = float(max(1e-6, 0.8 * np.nanstd(np.asarray(y_fit, dtype=float))))
    weights = class_sample_weight(y, class_weight, n_classes) if spec.task_type != REGRESSION else None
    if row_weight is not None:
        rw = np.asarray(row_weight, dtype=float)
        weights = rw if weights is None else weights * rw
    n_folds = len(folds)
    n_fits = n_folds + (1 if refit_full else 0)
    best_iters: list[int] = []
    for i, (tr, va) in enumerate(folds):
        now = time.time()
        if i > 0:
            per_fold = (now - t_start) / i
            if now + per_fold > deadline_total + 0.15 * time_limit:
                raise ExperimentTimeout(f"{name}: прогноз времени превышает лимит после {i} фолдов")
        fold_deadline = min(deadline_total + 0.15 * time_limit, now + max(20.0, (deadline_total - now) / (n_fits - i)))
        Xtr, Xva, Xte = X.iloc[tr], X.iloc[va], X_test
        if extra_fn is not None:
            e_tr, e_va, e_te = extra_fn(tr, va)
            Xtr, Xva, Xte = _with_extra(Xtr, e_tr), _with_extra(Xva, e_va), _with_extra(X_test, e_te)
        wtr = weights[tr] if weights is not None else None
        model, imp = fitter(spec, Xtr, y_fit[tr], Xva, y_fit[va], wtr, params, n_jobs, seed + i, n_classes, fold_deadline)
        pva = _predict(model, Xva, spec, n_classes, model_name)
        pte = _predict(model, Xte, spec, n_classes, model_name)
        if tf:
            pva, pte = tf.inverse(pva), tf.inverse(pte)
        if off_tr is not None:
            pva, pte = pva + off_tr[va], pte + off_te
        oof[va] = pva
        test_pred += pte / n_folds
        fs = score(spec, y[va], pva, None if score_weight is None else score_weight[va])
        fold_scores.append(fs)
        if imp is not None:
            imps.append(imp)
        bi = getattr(model, "_best_iter", None)
        if bi:
            best_iters.append(int(bi))
        LOG.info("  %s fold %d/%d: %s=%.5f (%.0fs) %s", name, i + 1, n_folds, spec.metric, fs, time.time() - now, mem_info())
        del model
    if refit_full and best_iters and model_name in ("lgb", "xgb", "cb", "et"):
        now = time.time()
        per_fold = (now - t_start) / max(1, n_folds)
        refit_deadline = min(deadline_total + 0.5 * time_limit, now + per_fold * 2.5 + 60)
        try:
            n_iter = int(np.mean(best_iters) * 1.1) + 10
            p2 = {**params, "n_estimators": n_iter, "no_es": True}
            Xall, Xte = X, X_test
            if extra_fn is not None:
                e_all, _, e_te = extra_fn(None, None)
                Xall, Xte = _with_extra(X, e_all), _with_extra(X_test, e_te)
            # eval_set нужен фиттерам формально; берём последний валидационный фолд
            va = folds[-1][1]
            model, _ = fitter(spec, Xall, y_fit, Xall.iloc[va], y_fit[va], weights, p2, n_jobs, seed + 100, n_classes, refit_deadline)
            pte = _predict(model, Xte, spec, n_classes, model_name)
            if tf:
                pte = tf.inverse(pte)
            if off_te is not None:
                pte = pte + off_te
            test_pred = pte
            LOG.info("  %s refit на всём train: %d итераций (%.0fs)", name, n_iter, time.time() - now)
            del model
        except Exception as e:  # noqa: BLE001
            LOG.warning("  %s refit не удался (%s) — тест предсказан средним по фолдам", name, e)
    total = masked_score(spec, y, oof, score_weight)
    importances = None
    if imps:
        importances = pd.concat(imps, axis=1).mean(axis=1).sort_values(ascending=False)
    res = CVResult(name=name, oof=oof, test_pred=test_pred, fold_scores=fold_scores, score=total,
                   elapsed=time.time() - t_start, importances=importances,
                   config={"model": model_name, "params": params, "target_tf": target_tf, "class_weight": class_weight},
                   n_folds_done=n_folds)
    LOG.info("%s: CV %s=%.5f (folds %s) за %.0fs", name, spec.metric, total,
             [round(s, 4) for s in fold_scores], res.elapsed)
    return res
