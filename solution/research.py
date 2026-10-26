"""Цикл AutoResearch: гипотеза → эксперимент (CV) → оценка → принять/отклонить.

Гипотезы берутся из банка (код), порядок и отбор — LLM (если доступна) или приоритет по умолчанию.
Каждый эксперимент ограничен по времени и завёрнут в try/except. После каждого улучшения
submission.csv перезаписывается. В конце — блендинг OOF-предсказаний и подбор весов классов.
"""
from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd

import llm
from common import LOG, Budget, ExperimentLog, mem_info, n_jobs, safe_call
from entity import EntityEncoder, context_columns
from models import CVResult, ExperimentTimeout, masked_score, oof_mask, run_cv
from preprocess import FeatureBuilder, _sanitize_name, sanitize_columns
from submit import write_submission
from task_parser import BINARY, LABEL_METRICS, MULTICLASS, REGRESSION, TaskSpec
from validation import (adversarial_weights, duplicate_groups, effective_sample_share, estimate_test_priors, is_better,
                        make_folds, row_group_ids, score, split_duplicate_groups, tune_group_split,
                        shift_feature_pruning, tune_class_weights_cv)

# ----------------------------------------------------------------- банк гипотез
# cost — ориентировочная стоимость относительно быстрого baseline (×t0)
HYPOTHESES: list[dict[str, Any]] = [
    {"id": "lgb_full", "desc": "LightGBM с меньшим learning_rate и ранней остановкой", "cost": 1.0, "for": "all"},
    {"id": "log_target", "desc": "регрессия на log1p(target) с обратным преобразованием", "cost": 1.0, "for": "regression"},
    {"id": "sqrt_target", "desc": "регрессия на sqrt(target)", "cost": 1.0, "for": "regression"},
    {"id": "cw_balanced", "desc": "веса классов balanced (под Macro F1)", "cost": 1.0, "for": "classification"},
    {"id": "cw_sqrt", "desc": "мягкие веса классов sqrt(balanced)", "cost": 1.0, "for": "classification"},
    {"id": "fe1", "desc": "признаки: частоты категорий, индикаторы пропусков", "cost": 1.2, "for": "all"},
    {"id": "fe2", "desc": "признаки: взаимодействия важных числовых, групповые средние", "cost": 1.5, "for": "all"},
    {"id": "catboost", "desc": "CatBoost (нативные категории, другой тип бустинга)", "cost": 2.5, "for": "all"},
    {"id": "xgboost", "desc": "XGBoost hist", "cost": 1.5, "for": "all"},
    {"id": "lgb_tune", "desc": "подбор гиперпараметров LightGBM (Optuna, ограничен по времени)", "cost": 4.0, "for": "all"},
    {"id": "lgb_big", "desc": "LightGBM: больше листьев, сильнее регуляризация", "cost": 1.3, "for": "all"},
    {"id": "lgb_dart_like", "desc": "LightGBM: мелкие деревья, малый lr, много итераций", "cost": 1.8, "for": "all"},
    {"id": "seeds", "desc": "усреднение лучшей модели по 3 сидам", "cost": 2.2, "for": "all"},
    {"id": "entity_te", "desc": "история таргета по повторяющейся сущности (здание/клиент): среднее, последнее значение, число наблюдений", "cost": 1.3, "for": "all"},
    {"id": "drop_context", "desc": "убрать признаки, чьи значения в тесте не встречались в train (погода нового года и т.п.)", "cost": 1.0, "for": "all"},
    {"id": "drop_time", "desc": "убрать саму временную колонку (тест — новый период, модель не умеет экстраполировать)", "cost": 1.0, "for": "time"},
    {"id": "entity_lags", "desc": "лаги признаков сущности: значение в прошлом периоде и его изменение", "cost": 1.3, "for": "time"},
    {"id": "drop_context_all", "desc": "убрать контекстные признаки и всё, что с ними сильно коррелирует", "cost": 1.0, "for": "all"},
    {"id": "drop_shift", "desc": "убрать признаки, по которым тест сильнее всего отличается от train (adversarial validation)", "cost": 1.0, "for": "all"},
    {"id": "shift_weights", "desc": "обучение с весами «похожести строки на тест» (importance weighting при сдвиге)", "cost": 1.0, "for": "all"},
    {"id": "entity_resid", "desc": "регрессия на остаток от истории сущности: таргет минус последнее известное значение у той же сущности", "cost": 1.3, "for": "time"},
    {"id": "ctx_norm", "desc": "контекстные признаки нормируются внутри периода (z-score): уровень нового периода неизвестен, а положение относительно других строк того же периода переносится", "cost": 1.0, "for": "time"},
    {"id": "ctx_norm_keep", "desc": "нормированный контекст добавляется к сырому (сырой не удаляется)", "cost": 1.0, "for": "time"},
    {"id": "ctx_lag", "desc": "изменение нормированного контекста относительно прошлого периода той же сущности", "cost": 1.0, "for": "time"},
    {"id": "recency", "desc": "веса свежести: поздние периоды train важнее при обучении (тест — следующий период)", "cost": 1.0, "for": "time"},
    {"id": "huber", "desc": "устойчивая функция потерь Huber на текущей модели (выбросы таргета меньше тянут предсказание)", "cost": 1.0, "for": "regression"},
    {"id": "extra_trees", "desc": "ExtraTrees (случайные пороги) — модель другого типа для разнообразия бленда", "cost": 1.0, "for": "all"},
]
# cost — ориентировочная стоимость в единицах времени "полной" LightGBM-модели (t_full ≈ 3-5 × быстрый baseline)
APPLY_PRIOR_SHIFT = False  # поправка долей классов по EM-оценке (v2: включена; v5/v6: выключена — на public 17.0 против 15.8)
CLASS_WEIGHT_CLIP: tuple[float, float] | None = (1 / 3, 3.0)  # обрезка множителей классов (v2: None)
MASK_UNSEEN_LEVELS = True  # маска невиданных категорий при валидации по времени (v4); False = валидация как в v3
# v11 (строгие веса похожести на тест в метрике CV: к среднему, 0.1..10, shift_weights с допуском 1%) = 24.89 на public
# против 26.56 у v10 → выключено; True возвращает поведение v11
SHIFT_CV_STRICT = False
SCORE_WEIGHT_CLIP = (0.1, 10.0) if SHIFT_CV_STRICT else (0.3, 3.0)  # обрезка весов строк в метрике CV
SCORE_WEIGHT_NORM = "mean" if SHIFT_CV_STRICT else "median"
SCORE_WEIGHT_MIN_ESS = 0.3  # минимальная доля эффективной выборки при взвешивании метрики (иначе веса сглаживаются)
TRAIN_WEIGHT_CLIP = (0.2, 5.0)  # обрезка весов строк при обучении (гипотеза shift_weights)
SHIFT_HYPOTHESES = ["shift_weights", "drop_shift"] if SHIFT_CV_STRICT else ["drop_shift", "shift_weights"]
SHIFT_TOLERANCE = 0.01 if SHIFT_CV_STRICT else 0.005  # допустимая потеря взвешенной CV ради устойчивости к сдвигу
# v12: деление блоков одинаковых строк теста между классами в долях вероятностей (Macro F1), параметры по OOF
# с перекрёстной проверкой по половинам групп (validation.tune_group_split)
GROUP_SPLIT = True
# структурные гипотезы (про устройство данных, а не про модель) идут первыми независимо от плана LLM
STRUCT_HYPOTHESES = ["entity_te", "entity_lags", "entity_resid", "drop_context", "drop_context_all", "ctx_norm", "ctx_norm_keep", "ctx_lag", "recency"]
# True = регрессия ровно как в v5 (без entity_resid и тюнинга XGBoost, 24 раунда добора) — для точного измерения
# вклада классификации на платформе; False = новые гипотезы регрессии включены
REG_V5_COMPAT = False
# True = при валидации вперёд по времени добор времени как в v7 (26.22): до 48 раундов, тюнинг только пока есть
# улучшения, «медленные» модели одним сидом, сиды для всех семейств. v9 (добор до конца бюджета) дал на платформе
# 25.76 против 26.22 при той же классификации — проверяем, не переподбирает ли долгий поиск регрессию по 2 годам
# валидации. На классификацию (обычная CV) флаг не влияет.
EXTRA_TIME_V7_FOR_TIME_CV = True
# при валидации вперёд по времени фолдов мало (2–3) и разброс одной модели велик (на задаче 1 один и тот же
# конфиг даёт 30.9..34.7 в зависимости от сида) → каждая гипотеза оценивается средним по нескольким сидам
EVAL_SEEDS_TIME = 3
DEFAULT_ORDER = {
    REGRESSION: ["drop_shift", "shift_weights", "lgb_full", "entity_te", "drop_context", "log_target", "sqrt_target", "huber", "fe1", "xgboost", "lgb_tune", "catboost", "extra_trees", "fe2", "lgb_big", "lgb_dart_like", "seeds"],
    MULTICLASS: ["drop_shift", "shift_weights", "cw_balanced", "cw_sqrt", "lgb_full", "entity_te", "drop_context", "fe1", "xgboost", "lgb_tune", "catboost", "extra_trees", "fe2", "lgb_big", "lgb_dart_like", "seeds"],
    BINARY: ["drop_shift", "shift_weights", "lgb_full", "cw_sqrt", "entity_te", "drop_context", "fe1", "xgboost", "lgb_tune", "catboost", "extra_trees", "fe2", "lgb_big", "lgb_dart_like", "seeds"],
}
# когда тест — новый период: сначала структурные гипотезы (история сущности, контекстные признаки)
TIME_ORDER = {
    REGRESSION: ["entity_te", "entity_lags", "entity_resid", "drop_context", "drop_context_all", "ctx_norm", "ctx_norm_keep", "ctx_lag", "recency", "lgb_full", "drop_time", "fe1", "sqrt_target", "log_target", "huber", "xgboost", "lgb_tune", "catboost", "extra_trees", "fe2", "lgb_big", "lgb_dart_like", "seeds"],
    MULTICLASS: ["entity_te", "entity_lags", "drop_context", "drop_context_all", "ctx_norm", "ctx_norm_keep", "ctx_lag", "recency", "cw_sqrt", "cw_balanced", "lgb_full", "drop_time", "fe1", "xgboost", "lgb_tune", "catboost", "extra_trees", "fe2", "lgb_big", "lgb_dart_like", "seeds"],
    BINARY: ["entity_te", "entity_lags", "drop_context", "drop_context_all", "ctx_norm", "ctx_norm_keep", "ctx_lag", "recency", "lgb_full", "cw_sqrt", "drop_time", "fe1", "xgboost", "lgb_tune", "catboost", "extra_trees", "fe2", "lgb_big", "lgb_dart_like", "seeds"],
}


def data_profile(train: pd.DataFrame, test: pd.DataFrame, spec: TaskSpec, fb: FeatureBuilder) -> dict[str, Any]:
    y = train[spec.target_col]
    prof: dict[str, Any] = {
        "n_train": int(len(train)), "n_test": int(len(test)), "n_features": int(len(fb.types.numeric) + len(fb.types.categorical)),
        "n_numeric": len(fb.types.numeric), "n_categorical": len(fb.types.categorical),
        "n_datetime": len(fb.types.datetime), "n_text": len(fb.types.text), "dropped": fb.types.dropped,
        "missing_share": float(train[fb.types.numeric + fb.types.categorical].isna().mean().mean()) if (fb.types.numeric + fb.types.categorical) else 0.0,
        "high_cardinality_cats": {c: len(fb.cat_levels[c]) for c in fb.high_card},
    }
    if spec.task_type == REGRESSION:
        yy = y.dropna().astype(float)
        prof["target"] = {"min": float(yy.min()), "median": float(yy.median()), "mean": float(yy.mean()), "max": float(yy.max()),
                          "std": float(yy.std()), "skew": float(yy.skew()), "nonneg": bool(yy.min() >= 0)}
    else:
        vc = y.value_counts()
        prof["target"] = {"n_classes": int(len(vc)), "class_share": {str(k): round(float(v) / len(y), 4) for k, v in vc.items()},
                          "imbalance_ratio": float(vc.max() / max(1, vc.min()))}
    return prof


class Researcher:
    def __init__(self, spec: TaskSpec, train: pd.DataFrame, test: pd.DataFrame, sample: pd.DataFrame | None,
                 budget: Budget, xlog: ExperimentLog, task_text: str):
        self.spec, self.train, self.test, self.sample = spec, train, test, sample
        self.budget, self.xlog, self.task_text = budget, xlog, task_text
        self.n_jobs = n_jobs()
        self.results: dict[str, CVResult] = {}
        self.best: CVResult | None = None
        self.best_cfg: dict[str, Any] = {}
        self.class_weights: np.ndarray | None = None
        self.t0 = 60.0  # время быстрого baseline
        self.t_full = 180.0  # время полной LightGBM-модели (уточняется по факту)
        self.features_cache: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
        self.submission_written = False
        self.tested: list[str] = []
        self.entity: EntityEncoder | None = None
        self.context_cols: list[str] = []
        self.refit_full = False
        self.cw_for: str | None = None  # для какого результата подобраны веса классов
        self.score_weight: np.ndarray | None = None  # веса строк в метрике (adversarial validation)
        self.adv_raw: np.ndarray | None = None  # «сырые» веса похожести на тест (для обучения)
        self.adv_auc = 0.0
        self.shift_drop: list[str] = []  # признаки, «делающие» сдвиг train/test
        self.feature_cols: list[str] = []
        self._study = None
        self._study_sig = None

    # ------------------------------------------------------------- подготовка
    def prepare(self) -> None:
        spec = self.spec
        tr = self.train
        tr = tr[tr[spec.target_col].notna()].reset_index(drop=True)
        self.train = tr
        feature_cols = [c for c in tr.columns if c not in (spec.target_col, spec.id_col) and c in self.test.columns]
        self.feature_cols = feature_cols
        if spec.task_type == REGRESSION:
            self.y = tr[spec.target_col].astype(float).values
            self.classes, self.n_classes = [], 1
        else:
            self.classes = sorted(tr[spec.target_col].unique().tolist(), key=lambda v: str(v))
            if spec.task_type == BINARY and len(self.classes) == 2 and spec.positive_class is not None:
                # порядок [отрицательный, положительный]: proba[:, 1] и F1 — по положительному классу
                pos = [c for c in self.classes if str(c) == str(spec.positive_class)]
                if pos and str(self.classes[1]) != str(pos[0]):
                    self.classes = [c for c in self.classes if str(c) != str(pos[0])] + pos
                    LOG.info("классы переупорядочены: отрицательный %r, положительный %r", self.classes[0], self.classes[1])
            spec.classes = list(self.classes)
            mapping = {c: i for i, c in enumerate(self.classes)}
            self.y = tr[spec.target_col].map(mapping).astype(int).values
            self.n_classes = len(self.classes)
        self.fb = FeatureBuilder(tr, self.test, feature_cols, spec.cat_cols_hint,
                                 target=tr[spec.target_col] if spec.task_type == REGRESSION else None)
        self.profile = data_profile(tr, self.test, spec, self.fb)
        LOG.info("профиль данных: %s", json.dumps(self.profile, ensure_ascii=False)[:1500])
        n_splits = 5
        if len(tr) * max(1, self.profile["n_features"]) > 6e7:
            n_splits = 3
        periods = None
        if spec.time_col and spec.time_col in tr.columns:
            periods = pd.to_numeric(tr[spec.time_col], errors="coerce").fillna(-1).values
        # группы точных дубликатов строк: при случайной CV одинаковые строки попадали и в train, и в валидацию
        # (UNSW-NB15: 38% повторов) — CV завышалась, а тюнинг подгонялся под запоминание
        self.dup_groups: np.ndarray | None = None
        self.test_groups: np.ndarray | None = None  # блоки одинаковых строк теста (для деления между классами)
        self.group_split: tuple[int, float, float] | None = None
        self.group_split_for: str | None = None
        if periods is None:
            try:
                self.dup_groups = duplicate_groups(tr[feature_cols])
                self.profile["duplicate_cv"] = self.dup_groups is not None
                if self.dup_groups is not None and GROUP_SPLIT and spec.task_type != REGRESSION:
                    tg = row_group_ids(self.test[feature_cols])
                    share = 1.0 - len(np.unique(tg)) / max(1, len(tg))
                    self.profile["test_duplicate_share"] = round(share, 3)
                    if share >= 0.05:
                        self.test_groups = tg
                        LOG.info("дубликаты строк признаков в тесте: %.1f%% — блоки будут делиться между классами по OOF", 100 * share)
            except Exception as e:  # noqa: BLE001
                LOG.warning("поиск дубликатов не удался: %s", e)
        self.folds = make_folds(spec, self.y, n_splits=n_splits, periods=periods, groups=self.dup_groups)
        if periods is not None and MASK_UNSEEN_LEVELS:
            self.folds = self._mask_unseen_levels(self.folds)
        self.n_splits = len(self.folds)
        self.refit_full = periods is not None and len(self.folds) <= 3 and len(np.unique(periods)) > 1 \
            and any(len(va) + len(trn) < len(tr) for trn, va in self.folds)
        if self.refit_full:
            LOG.info("валидация по времени → финальные модели дообучаются на всём train")
        self.profile["time_col"] = spec.time_col
        self.profile["validation"] = "time-forward" if self.refit_full else "kfold"
        # сущности и контекстные признаки
        try:
            self.entity = EntityEncoder(tr, self.test, feature_cols, self.y, spec.task_type, spec.time_col, self.n_classes,
                                        groups=self.dup_groups)
            key = self.entity.search_key()
            self.profile["entity_key"] = key
            self.profile["entity_test_coverage"] = round(self.entity.test_coverage, 3)
        except Exception as e:  # noqa: BLE001
            LOG.warning("поиск сущности не удался: %s", e)
            self.entity = None
        self.context_cols_all: list[str] = []
        try:
            self.context_cols = context_columns(tr, self.test, self.fb.types.numeric, spec.time_col)
            self.profile["context_cols"] = len(self.context_cols)
            if self.context_cols:
                num = [c for c in self.fb.types.numeric if c != spec.time_col]
                corr = tr[num].corr().abs()
                extra = [c for c in num if c not in self.context_cols and corr.loc[c, self.context_cols].max() >= 0.8]
                self.context_cols_all = sorted(set(self.context_cols) | set(extra))
                self.profile["context_cols_all"] = len(self.context_cols_all)
        except Exception as e:  # noqa: BLE001
            LOG.warning("поиск контекстных признаков не удался: %s", e)
        self.ctx_norm_feats: tuple[pd.DataFrame, pd.DataFrame] | None = None
        try:
            self._build_ctx_norm()
        except Exception as e:  # noqa: BLE001
            LOG.warning("нормировка контекстных признаков не удалась: %s", e)
        # adversarial validation: если тест заметно отличается от train, метрика взвешивается по «похожести на тест»
        if not spec.time_col:
            try:
                Xb, Xtb = self.features("base")
                w, auc, top, raw = adversarial_weights(Xb, Xtb, n_jobs=self.n_jobs, clip=SCORE_WEIGHT_CLIP,
                                                       min_ess=SCORE_WEIGHT_MIN_ESS, normalize=SCORE_WEIGHT_NORM)
                self.adv_auc = auc
                self.profile["adversarial_auc"] = round(auc, 3)
                self.profile["shift_features"] = top[:5]
                LOG.info("adversarial validation: AUC=%.3f, признаки сдвига %s", auc, top[:5])
                if w is not None:
                    self.score_weight = w
                    self.adv_raw = raw
                    LOG.info("метрика CV взвешена по похожести на тест (веса %.2f..%.2f, эффективная выборка %.0f%%)",
                             w.min(), w.max(), 100 * effective_sample_share(w))
                    # какие признаки «делают» сдвиг: жадно убираем, пока тест не перестанет отличаться от train
                    dropped, aucs = shift_feature_pruning(Xb, Xtb, n_jobs=self.n_jobs)
                    self.shift_drop = dropped
                    self.profile["shift_drop"] = dropped
                    LOG.info("признаки сдвига для гипотезы drop_shift: %s (AUC по шагам %s)", dropped,
                             [round(a, 3) for a in aucs])
            except Exception as e:  # noqa: BLE001
                LOG.warning("adversarial validation не удалась: %s", e)
        self.ctx_lag_feats: tuple[pd.DataFrame, pd.DataFrame] | None = None
        try:
            self._build_ctx_lag()
        except Exception as e:  # noqa: BLE001
            LOG.warning("лаги контекста не удались: %s", e)
        self.lag_cols: list[str] = []
        if self.entity is not None and self.entity.key and spec.time_col:
            try:
                ctx = set(self.context_cols_all or self.context_cols)
                self.lag_cols = self.entity.choose_lag_cols([c for c in self.fb.types.numeric if c not in ctx])
            except Exception as e:  # noqa: BLE001
                LOG.warning("выбор лагов не удался: %s", e)

    def _mask_unseen_levels(self, folds: list[tuple[np.ndarray, np.ndarray]]) -> list[tuple[np.ndarray, np.ndarray]]:
        """При валидации вперёд по времени строки с уровнями категорий, которых не было в обучающих периодах
        (новый штат/магазин/регион), исключаются из валидации: реальный тест их увидит в полном train,
        а в CV они дают огромную систематическую ошибку и искажают выбор гипотез."""
        cats = [c for c in self.fb.types.categorical if self.train[c].nunique() <= 100]
        if not cats:
            return folds
        out = []
        for tr_idx, va_idx in folds:
            keep = np.ones(len(va_idx), dtype=bool)
            for c in cats:
                col = self.train[c]
                seen = set(col.iloc[tr_idx].dropna().unique())
                v = col.iloc[va_idx]
                keep &= ~(v.notna().values & ~v.isin(seen).values)
            dropped = int((~keep).sum())
            if dropped and dropped < 0.9 * len(va_idx):
                LOG.info("валидация: исключено %d строк с невиданными в обучении категориями (из %d)", dropped, len(va_idx))
                va_idx = va_idx[keep]
            out.append((tr_idx, va_idx))
        return out

    def features(self, level: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        if level not in self.features_cache:
            # строим на объединённом train+test, чтобы частоты/групповые статистики были согласованы
            n_tr = len(self.train)
            cols = [c for c in self.test.columns if c in self.train.columns]
            both = pd.concat([self.train[cols], self.test[cols]], axis=0, ignore_index=True)
            XX = sanitize_columns(self.fb.build(both, level))
            X, Xt = XX.iloc[:n_tr].reset_index(drop=True), XX.iloc[n_tr:].reset_index(drop=True)
            del XX, both
            self.features_cache[level] = (X, Xt)
            LOG.info("признаки уровня %s: %d колонок", level, X.shape[1])
        return self.features_cache[level]

    # ------------------------------------------------------------- запуск эксперимента
    def experiment(self, name: str, cfg: dict[str, Any], time_limit: float) -> CVResult | None:
        """Запускает CV по конфигурации. Любая ошибка → None (гипотеза отклонена)."""
        t0 = time.time()
        cfg = dict(cfg)
        tol = float(cfg.pop("accept_tol", 0.0) or 0.0)  # допуск по CV (только для гипотез про сдвиг)
        best_before = self.best.score if self.best else None
        try:
            X, Xt = self.features(cfg.get("level", "base"))
            drop = [_sanitize_name(c) for c in (cfg.get("drop_features") or [])]
            if drop:
                X, Xt = X.drop(columns=drop, errors="ignore"), Xt.drop(columns=drop, errors="ignore")
            if cfg.get("ctx_norm") and self.ctx_norm_feats is not None:
                ztr, zte = self.ctx_norm_feats
                X = pd.concat([X.reset_index(drop=True), ztr.reset_index(drop=True)], axis=1)
                Xt = pd.concat([Xt.reset_index(drop=True), zte.reset_index(drop=True)], axis=1)
            if cfg.get("ctx_lag") and getattr(self, "ctx_lag_feats", None) is not None:
                ltr, lte = self.ctx_lag_feats
                X = pd.concat([X.reset_index(drop=True), ltr.reset_index(drop=True)], axis=1)
                Xt = pd.concat([Xt.reset_index(drop=True), lte.reset_index(drop=True)], axis=1)
            extra_fn = None
            if cfg.get("entity") and self.entity is not None and self.entity.key:
                self.entity.use_lags = bool(cfg.get("entity_lags"))
                extra_fn = self.entity.build
            row_w = None
            if cfg.get("row_weight") == "adv":
                row_w = self.adv_train_weight()
            elif cfg.get("row_weight") == "recency":
                row_w = self.recency_weight()
            offset = self._entity_offsets(cfg["resid"]) if cfg.get("resid") else None
            if cfg.get("resid") and offset is None:
                raise RuntimeError("остаток по сущности недоступен (нет ключа/времени)")
            n_seeds = self.eval_seeds(name)
            runs: list[CVResult] = []
            for k in range(n_seeds):
                try:
                    r_k = run_cv(name if k == 0 else f"{name}~{k}", cfg.get("model", "lgb"), cfg.get("params", {}), X, self.y, Xt,
                                 self.folds, self.spec, target_tf=cfg.get("target_tf", "none"), class_weight=cfg.get("class_weight"),
                                 time_limit=time_limit / n_seeds, n_jobs=self.n_jobs, seed=cfg.get("seed", 42) + 1000 * k,
                                 n_classes=self.n_classes, extra_fn=extra_fn, refit_full=self.refit_full,
                                 score_weight=self.score_weight, row_weight=row_w, offset=offset)
                except ExperimentTimeout:
                    if not runs:
                        raise
                    LOG.warning("  %s: сид %d не уложился по времени — усредняю %d сид(ов)", name, k, len(runs))
                    break
                runs.append(r_k)
            res = self._merge_seed_runs(name, runs)
            res.config = dict(cfg)
            self.results[name] = res
            self.prune_results()
            if cfg.get("model", "lgb") == "lgb" and cfg.get("params", {}).get("learning_rate", 0.1) <= 0.05                     and not name.startswith("tune_"):
                self.t_full = max(30.0, 0.5 * self.t_full + 0.5 * res.elapsed)  # уточняем оценку времени полной модели
            improved = is_better(self.spec, res.score, best_before)
            tolerated = (not improved and tol > 0 and best_before is not None and np.isfinite(res.score)
                         and is_better(self.spec, res.score, best_before, -tol))
            self.xlog.add({"name": name, "status": "ok", "score": res.score, "best_before": best_before,
                           "improved": improved, "tolerated": tolerated, "elapsed": round(res.elapsed, 1), "config": cfg,
                           "folds": [round(s, 5) for s in res.fold_scores]})
            if improved or tolerated:
                self.best, self.best_cfg = res, dict(cfg)
                if tolerated:
                    LOG.info(">>> ПРИНЯТО с допуском %s: %s %s (было %s; потеря в пределах %.1f%% ради устойчивости к сдвигу)",
                             name, self.spec.metric, f"{res.score:.5f}", f"{best_before:.5f}", 100 * tol)
                else:
                    LOG.info(">>> ПРИНЯТО %s: %s %s (было %s)", name, self.spec.metric, f"{res.score:.5f}",
                             f"{best_before:.5f}" if best_before is not None else "-")
                if name == "drop_shift":
                    self._after_shift_drop(cfg)
                self.write_best(tag=name)
            else:
                LOG.info("отклонено %s: %s не лучше %s", name, f"{res.score:.5f}",
                         f"{best_before:.5f}" if best_before is not None else "-")
            return res
        except ExperimentTimeout as e:
            LOG.warning("таймаут эксперимента %s: %s", name, e)
            self.xlog.add({"name": name, "status": "timeout", "elapsed": round(time.time() - t0, 1), "config": cfg, "note": str(e)})
        except MemoryError:
            LOG.error("MemoryError в %s", name)
            self.xlog.add({"name": name, "status": "error", "elapsed": round(time.time() - t0, 1), "config": cfg, "note": "MemoryError"})
        except Exception as e:  # noqa: BLE001
            LOG.exception("ошибка эксперимента %s: %s", name, e)
            self.xlog.add({"name": name, "status": "error", "elapsed": round(time.time() - t0, 1), "config": cfg, "note": f"{type(e).__name__}: {e}"})
        return None

    def write_best(self, tag: str = "") -> None:
        if self.best is None:
            return
        try:
            clip = None
            if self.spec.task_type == REGRESSION:
                lo, hi = float(np.min(self.y)), float(np.max(self.y))
                span = hi - lo
                clip = (lo - 0.05 * span if lo < 0 else lo, hi + 0.05 * span)
            cw = self.class_weights if (self.class_weights is not None and self.cw_for == self.best.name) else None
            labels = None
            if (self.group_split is not None and self.group_split_for == self.best.name and self.test_groups is not None
                    and np.ndim(self.best.test_pred) == 2 and not self.spec.proba_columns):
                labels = split_duplicate_groups(self.best.test_pred, self.test_groups, *self.group_split, class_weights=cw)
            write_submission(self.spec, self.test, self.best.test_pred, self.sample, self.classes,
                             class_weights=cw, tag=tag, clip_range=clip, labels_override=labels)
            self.submission_written = True
        except Exception as e:  # noqa: BLE001
            LOG.exception("не удалось записать submission (%s): %s", tag, e)

    # ------------------------------------------------------------- baseline
    def run_baseline(self) -> None:
        spec = self.spec
        limit = max(120.0, min(900.0, self.budget.remaining_for_research() * 0.25))
        cfg = {"model": "lgb", "level": "base", "target_tf": "none", "class_weight": None,
               "params": {"learning_rate": 0.1, "n_estimators": 600, "num_leaves": 63, "early_stopping": 50}}
        if spec.task_type != REGRESSION and self.profile["target"]["imbalance_ratio"] > 20 and spec.metric != "logloss":
            cfg["class_weight"] = "sqrt"  # при logloss веса классов портят калибровку вероятностей
        if spec.task_type == REGRESSION and spec.metric == "rmsle" and self.profile["target"].get("nonneg", True):
            cfg["target_tf"] = "log1p"  # RMSLE = RMSE в логарифмах: учимся сразу в нужной шкале
        t = time.time()
        res = self.experiment("baseline_lgb", cfg, time_limit=limit)
        # t0 — время одной (одно-сидовой) быстрой модели: при усреднении по сидам делим на их число
        self.t0 = max(10.0, (time.time() - t) / max(1, self.eval_seeds("baseline_lgb")))
        self.t_full = 4.0 * self.t0
        if res is None:
            # аварийный запасной baseline: мало деревьев, 3 фолда линейная модель
            LOG.warning("baseline LightGBM не удался — пробую линейную модель")
            cfg2 = {"model": "linear", "level": "base", "params": {}}
            self.experiment("baseline_linear", cfg2, time_limit=limit)
        if self.best is not None and self.best.importances is not None:
            self.fb.set_important(self.best.importances.index.tolist())
            LOG.info("топ признаков: %s", self.best.importances.head(10).round(1).to_dict())

    # ------------------------------------------------------------- план гипотез
    def plan(self) -> list[str]:
        spec = self.spec
        kind = "classification" if spec.is_classification() else "regression"
        kinds = ("all", kind) + (("time",) if spec.time_col else ())
        avail = [h for h in HYPOTHESES if h["for"] in kinds]
        order_src = TIME_ORDER if spec.time_col else DEFAULT_ORDER
        default = [h for h in order_src[spec.task_type] if any(x["id"] == h for x in avail)]
        if self.entity is None or not self.entity.key:
            default = [h for h in default if h != "entity_te"]
        if not self.context_cols:
            default = [h for h in default if h not in ("drop_context", "drop_context_all")]
        if len(self.context_cols_all) <= len(self.context_cols):
            default = [h for h in default if h != "drop_context_all"]
        if not self.lag_cols:
            default = [h for h in default if h != "entity_lags"]
        if not self.shift_drop:
            default = [h for h in default if h != "drop_shift"]
        if self.adv_raw is None:
            default = [h for h in default if h != "shift_weights"]
        if spec.task_type != REGRESSION or self.entity is None or not self.entity.key or REG_V5_COMPAT:
            default = [h for h in default if h != "entity_resid"]
        if self.ctx_norm_feats is None or REG_V5_COMPAT:
            default = [h for h in default if h not in ("ctx_norm", "ctx_norm_keep", "ctx_lag")]
        if getattr(self, "ctx_lag_feats", None) is None:
            default = [h for h in default if h != "ctx_lag"]
        if not self.refit_full or REG_V5_COMPAT:
            default = [h for h in default if h != "recency"]
        # эвристические правки
        if spec.task_type == REGRESSION and not self.profile["target"].get("nonneg", True):
            default = [h for h in default if h not in ("log_target", "sqrt_target")]
        if spec.task_type == REGRESSION and abs(self.profile["target"].get("skew", 0)) < 0.5:
            default = [h for h in default if h != "log_target"] + ["log_target"]
        if spec.task_type != REGRESSION and self.profile["target"]["imbalance_ratio"] < 3:
            default = [h for h in default if h not in ("cw_balanced",)]
        if spec.task_type != REGRESSION and spec.metric == "logloss":
            default = [h for h in default if h not in ("cw_balanced", "cw_sqrt")]
        if spec.task_type == REGRESSION and spec.metric not in ("rmse", "mse", "r2"):
            default = [h for h in default if h != "huber"]  # Huber — замена квадратичной потери; при L1-метриках она уже L1
        if not self.fb.types.categorical:
            default = [h for h in default if h != "catboost"] + ["catboost"]
        system = ("Ты ML-исследователь. Дан профиль данных и банк гипотез для улучшения табличной модели. "
                  "Верни JSON {\"order\": [ids по приоритету], \"skip\": [ids, которые не стоит пробовать], \"reason\": \"кратко\"}. "
                  "Используй только id из банка.")
        bank = "\n".join(f"- {h['id']}: {h['desc']} (стоимость ~{h['cost']}x baseline)" for h in avail)
        user = (f"Задача: {spec.describe()}\nЗаметки: {spec.notes}\nПрофиль данных: {json.dumps(self.profile, ensure_ascii=False)[:2500]}\n"
                f"Baseline {spec.metric}={self.best.score if self.best else None}, время baseline {self.t0:.0f}s, "
                f"осталось времени {self.budget.remaining_for_research():.0f}s.\n"
                f"Топ признаков: {self.best.importances.head(8).round(1).to_dict() if self.best is not None and self.best.importances is not None else '-'}\n"
                f"Банк гипотез:\n{bank}\nПорядок по умолчанию: {default}")
        ans = llm.ask_json("plan", system, user, mock_answer={"order": default, "skip": [], "reason": "mock"}, max_tokens=500)
        order = default
        if ans and isinstance(ans.get("order"), list):
            ids = {h["id"] for h in avail}
            llm_order = [str(x) for x in ans["order"] if str(x) in ids]
            raw_skip = ans.get("skip")
            skip = {str(x) for x in raw_skip} if isinstance(raw_skip, list) else set()
            if llm_order:
                order = llm_order + [h for h in default if h not in llm_order]
                # "skip" от LLM — не исключение, а конец очереди: дешёвые гипотезы всё равно проверим, если хватит времени
                order = [h for h in order if h not in skip] + [h for h in order if h in skip]
                LOG.info("план от LLM: %s (%s)", order, str(ans.get("reason", ""))[:200])
        # гипотезы про сдвиг train/test и про структуру данных (сущности, контекст) задают набор признаков —
        # они идут первыми независимо от плана LLM; LLM упорядочивает остальное
        pinned = [h for h in SHIFT_HYPOTHESES + (STRUCT_HYPOTHESES if spec.time_col else []) if h in default]
        if pinned:
            order = pinned + [h for h in order if h not in pinned]
        return order

    def replan(self, queue: list[str]) -> list[str]:
        """Переупорядочивает оставшиеся гипотезы с учётом журнала экспериментов (LLM; без LLM — без изменений)."""
        system = ("Ты ML-исследователь, ведёшь цикл AutoResearch. По журналу экспериментов реши, какие из оставшихся "
                  "гипотез запускать дальше и в каком порядке. Верни JSON {\"order\": [...], \"skip\": [...], \"reason\": \"...\"}. "
                  "Используй только id из списка оставшихся.")
        journal = self.xlog.summary(20)
        user = (f"Задача: {self.spec.describe()}\nЛучший результат: {self.best.name} {self.spec.metric}={self.best.score:.5f}\n"
                f"Лучшая конфигурация: {json.dumps(self.best_cfg, ensure_ascii=False, default=str)[:600]}\n"
                f"Журнал: {json.dumps(journal, ensure_ascii=False, default=str)[:3000]}\n"
                f"Осталось времени: {self.budget.remaining_for_research():.0f}s, время полной модели ~{self.t_full:.0f}s\n"
                f"Оставшиеся гипотезы: {queue}")
        ans = llm.ask_json("replan", system, user, mock_answer={"order": queue, "skip": [], "reason": "mock"}, max_tokens=400)
        if not ans or not isinstance(ans.get("order"), list):
            return queue
        ids = set(queue)
        order = [str(x) for x in ans["order"] if str(x) in ids]
        skip = {str(x) for x in (ans.get("skip") or []) if str(x) in ids}
        new_queue = ([h for h in order if h not in skip] + [h for h in queue if h not in order and h not in skip]
                     + [h for h in queue if h in skip])
        if new_queue != queue:
            LOG.info("перепланирование LLM: %s (%s)", new_queue, str(ans.get("reason", ""))[:200])
            self.xlog.add({"name": "replan", "status": "ok", "note": str(ans.get("reason", ""))[:200], "order": new_queue})
        return new_queue

    # ------------------------------------------------------------- конфигурации гипотез
    def cfg_for(self, hid: str) -> dict[str, Any] | None:
        base = dict(self.best_cfg) if self.best_cfg else {"model": "lgb", "level": "base", "params": {}}
        base.pop("accept_tol", None)
        base["params"] = dict(base.get("params", {}))
        full_params = {"learning_rate": 0.03, "n_estimators": 5000, "num_leaves": 63, "early_stopping": 150}
        if hid == "lgb_full":
            c = {**base, "model": "lgb", "params": {**full_params}}
        elif hid == "log_target":
            if base.get("resid"):
                return None  # на остатке преобразования таргета не применяются
            c = {**base, "target_tf": "log1p"}
        elif hid == "sqrt_target":
            if base.get("resid"):
                return None
            c = {**base, "target_tf": "sqrt"}
        elif hid == "entity_resid":
            c = {**base, "entity": True, "resid": "last", "target_tf": "none"}
        elif hid == "ctx_norm":
            # сырые контекстные признаки (и коррелирующие с ними) заменяются нормированными внутри периода
            c = {**base, "ctx_norm": True,
                 "drop_features": sorted(set(base.get("drop_features") or []) | set(self.context_cols_all or self.context_cols))}
        elif hid == "ctx_norm_keep":
            # нормированный контекст вместе с сырым: сырой возвращается, если был удалён
            ctx = set(self.context_cols_all or self.context_cols)
            c = {**base, "ctx_norm": True, "drop_features": sorted(set(base.get("drop_features") or []) - ctx)}
        elif hid == "ctx_lag":
            c = {**base, "ctx_norm": True, "ctx_lag": True}
        elif hid == "recency":
            c = {**base, "row_weight": "recency"}
        elif hid == "huber":
            if self.spec.task_type != REGRESSION:
                return None  # на остатке по сущности Huber уместен (хвосты остатков тяжёлые) — не исключаем
            m = base.get("model", "lgb")
            key, obj = {"lgb": ("objective", "huber"), "xgb": ("objective", "reg:pseudohubererror"),
                        "cb": ("loss_function", "Huber")}.get(m, (None, None))
            if key is None:
                return None
            c = {**base, "params": {**base["params"], key: obj}}
        elif hid == "extra_trees":
            c = {**base, "model": "et", "params": {"n_estimators": 300}}
        elif hid == "cw_balanced":
            c = {**base, "class_weight": "balanced"}
        elif hid == "cw_sqrt":
            c = {**base, "class_weight": "sqrt"}
        elif hid == "fe1":
            c = {**base, "level": "fe1"}
        elif hid == "fe2":
            c = {**base, "level": "fe2"}
        elif hid == "catboost":
            c = {**base, "model": "cb", "params": {"learning_rate": 0.06, "n_estimators": 3000, "depth": 6, "early_stopping": 100}}
        elif hid == "xgboost":
            c = {**base, "model": "xgb", "params": {"learning_rate": 0.05, "n_estimators": 3000, "max_depth": 7, "early_stopping": 100}}
        elif hid == "lgb_big":
            c = {**base, "model": "lgb", "params": {**full_params, "num_leaves": 127, "min_child_samples": 40, "reg_lambda": 5.0, "colsample_bytree": 0.6}}
        elif hid == "lgb_dart_like":
            c = {**base, "model": "lgb", "params": {**full_params, "learning_rate": 0.015, "num_leaves": 31, "n_estimators": 8000, "early_stopping": 300}}
        elif hid == "entity_te":
            c = {**base, "entity": True}
        elif hid == "entity_lags":
            c = {**base, "entity": True, "entity_lags": True}
        elif hid == "drop_context_all":
            c = {**base, "drop_features": sorted(set(base.get("drop_features") or []) | set(self.context_cols_all))}
        elif hid == "drop_context":
            c = {**base, "drop_features": sorted(set(base.get("drop_features") or []) | set(self.context_cols))}
        elif hid == "drop_time":
            c = {**base, "drop_features": sorted(set(base.get("drop_features") or []) | {self.spec.time_col})}
        elif hid == "drop_shift":
            c = {**base, "drop_features": sorted(set(base.get("drop_features") or []) | set(self.shift_drop)),
                 "accept_tol": self._shift_tolerance()}
        elif hid == "shift_weights":
            c = {**base, "row_weight": "adv"}
            if SHIFT_CV_STRICT:
                c["accept_tol"] = self._shift_tolerance()
        else:
            return None
        # гипотезы о таргете/признаках проверяются на текущей лучшей модели (честное сравнение с лучшим результатом)
        if c.get("model") == "lgb" and not c.get("params"):
            c["params"] = {**full_params}
        return c

    def eval_seeds(self, name: str) -> int:
        """Сколько сидов усреднять при оценке гипотезы: несколько — только при валидации вперёд по времени
        (мало фолдов, большой разброс) и не для проб тюнинга/сидов/медленных моделей."""
        if not self.refit_full or EVAL_SEEDS_TIME <= 1:
            return 1
        if name.startswith(("tune_", "xtune_", "seed_")):
            return 1
        if name.startswith("slow_") and EXTRA_TIME_V7_FOR_TIME_CV:
            return 1
        return EVAL_SEEDS_TIME

    def _merge_seed_runs(self, name: str, runs: list[CVResult]) -> CVResult:
        """Среднее OOF/теста по сидам; метрика — по усреднённому OOF (так же считаются бленды)."""
        if len(runs) == 1:
            return runs[0]
        oof = np.mean([r.oof for r in runs], axis=0)
        tp = np.mean([r.test_pred for r in runs], axis=0)
        sc = masked_score(self.spec, self.y, oof, self.score_weight)
        folds = []
        for _, va in self.folds:
            w = None if self.score_weight is None else self.score_weight[va]
            folds.append(score(self.spec, self.y[va], oof[va], w))
        imp = None
        if all(r.importances is not None for r in runs):
            imp = pd.concat([r.importances for r in runs], axis=1).mean(axis=1).sort_values(ascending=False)
        res = CVResult(name=name, oof=oof, test_pred=tp, fold_scores=folds, score=sc,
                       elapsed=float(np.mean([r.elapsed for r in runs])), importances=imp, config=dict(runs[0].config),
                       n_folds_done=runs[0].n_folds_done)
        LOG.info("%s: среднее по %d сидам -> %s=%.5f (сиды: %s)", name, len(runs), self.spec.metric, sc,
                 [round(r.score, 4) for r in runs])
        return res

    def _shift_tolerance(self) -> float:
        """Допустимая относительная потеря взвешенной CV ради устойчивости к сдвигу (в пределах шума CV).
        v11: взвешенная метрика стала строже (веса 0.1..10), и гипотезы shift_weights/drop_shift оцениваются ею
        честнее; допуск 1% покрывает «равные в пределах шума» случаи. Удаление признаков сдвига на задаче 2
        CV теряет заметно и не помогает на похожих на тест строках — его решает CV; веса при обучении помогали."""
        return SHIFT_TOLERANCE if self.adv_auc >= 0.8 else 0.0

    def _build_ctx_norm(self) -> None:
        """z-score контекстных признаков внутри периода (train — по своим периодам, test — по своим):
        уровень периода (например, погода года) неизвестен для нового периода, а относительное положение
        строки среди строк того же периода переносится на тест."""
        self.ctx_norm_feats = None
        if not (self.spec.time_col and self.context_cols):
            return
        tcol = self.spec.time_col
        p_tr = pd.to_numeric(self.train[tcol], errors="coerce").values.astype(float)
        p_te = pd.to_numeric(self.test[tcol], errors="coerce").values.astype(float)
        out_tr: dict[str, np.ndarray] = {}
        out_te: dict[str, np.ndarray] = {}
        for c in self.context_cols:
            v_tr = pd.to_numeric(self.train[c], errors="coerce").values.astype(float)
            v_te = pd.to_numeric(self.test[c], errors="coerce").values.astype(float)
            z_tr = np.full(len(v_tr), np.nan)
            z_te = np.full(len(v_te), np.nan)
            for arr, per, z in ((v_tr, p_tr, z_tr), (v_te, p_te, z_te)):
                for T in np.unique(per[~np.isnan(per)]):
                    m = per == T
                    vals = arr[m]
                    if np.all(np.isnan(vals)):
                        continue
                    mu, sd = float(np.nanmean(vals)), float(np.nanstd(vals))
                    z[m] = (vals - mu) / (sd if sd > 1e-12 else 1.0)
            name = "zctx_" + _sanitize_name(c)
            out_tr[name], out_te[name] = z_tr.astype("float32"), z_te.astype("float32")
        self.ctx_norm_feats = (pd.DataFrame(out_tr), pd.DataFrame(out_te))
        LOG.info("контекстные признаки, нормированные внутри периода: %d (гипотеза ctx_norm)", len(out_tr))

    def _build_ctx_lag(self) -> None:
        """Изменение нормированного контекста относительно прошлого периода той же сущности
        (стало ли «относительно холоднее» для этого здания). Не более 8 колонок."""
        self.ctx_lag_feats = None
        if self.ctx_norm_feats is None or self.entity is None or not self.entity.key or not self.spec.time_col:
            return
        ztr, zte = self.ctx_norm_feats
        cols = list(ztr.columns)[:8]
        gid = self.entity._codes(self.entity.key)
        n = len(self.train)
        g_tr, g_te = gid[:n], gid[n:]
        t_tr = pd.to_numeric(self.train[self.spec.time_col], errors="coerce").values.astype(float)
        df = pd.DataFrame({"g": g_tr, "t": t_tr})
        out_tr, out_te = {}, {}
        idx = pd.MultiIndex.from_arrays([g_tr, t_tr])
        for c in cols:
            df["v"] = ztr[c].values.astype(float)
            agg = df.groupby(["g", "t"]).v.mean().sort_index()
            prev = agg.groupby(level=0).shift(1)
            out_tr["d" + c] = (ztr[c].values - prev.reindex(idx).values).astype("float32")
            last = agg.reset_index().sort_values("t").groupby("g").v.last()
            out_te["d" + c] = (zte[c].values - last.reindex(g_te).values).astype("float32")
        self.ctx_lag_feats = (pd.DataFrame(out_tr), pd.DataFrame(out_te))
        LOG.info("лаги нормированного контекста по сущности: %d колонок (гипотеза ctx_lag)", len(out_tr))

    def _entity_offsets(self, kind: str) -> tuple[np.ndarray, np.ndarray] | None:
        """Базовый уровень таргета по истории сущности (последнее значение / среднее по прошлым периодам)
        для регрессии на остаток. Без истории — медиана train (остаток = просто сдвиг)."""
        if (self.entity is None or not self.entity.key or not self.spec.time_col or self.spec.task_type != REGRESSION):
            return None
        cache = getattr(self, "_offset_cache", {})
        if kind in cache:
            return cache[kind]
        tr_feat, _, te_feat = self.entity.build(None, None)
        if tr_feat is None or "ent_mean" not in tr_feat.columns:
            return None
        col = "ent_last" if kind == "last" and "ent_last" in tr_feat.columns else "ent_mean"
        b_tr = tr_feat[col].values.astype(float)
        b_te = te_feat[col].values.astype(float)
        b_tr = np.where(np.isnan(b_tr), tr_feat["ent_mean"].values.astype(float), b_tr)
        b_te = np.where(np.isnan(b_te), te_feat["ent_mean"].values.astype(float), b_te)
        fallback = float(np.nanmedian(self.y))
        out = (np.nan_to_num(b_tr, nan=fallback), np.nan_to_num(b_te, nan=fallback))
        cache[kind] = out
        self._offset_cache = cache
        LOG.info("остаток по сущности (%s): база известна для %.1f%% train и %.1f%% test строк", col,
                 100 * np.mean(~np.isnan(tr_feat[col].values.astype(float))), 100 * np.mean(~np.isnan(te_feat[col].values.astype(float))))
        return out

    def recency_weight(self, alpha: float = 2.0) -> np.ndarray | None:
        """Веса свежести: линейно от 1 (самый ранний период) до 1+alpha (последний период train)."""
        if not self.spec.time_col or self.spec.time_col not in self.train.columns:
            return None
        t = pd.to_numeric(self.train[self.spec.time_col], errors="coerce").values.astype(float)
        t = np.where(np.isnan(t), np.nanmin(t), t)
        span = max(1.0, float(np.nanmax(t) - np.nanmin(t)))
        w = 1.0 + alpha * (t - np.nanmin(t)) / span
        return w / w.mean()

    def adv_train_weight(self) -> np.ndarray | None:
        """Веса строк для обучения по «похожести на тест» (importance weighting), нормированы к среднему 1."""
        if self.adv_raw is None:
            return None
        w = np.clip(self.adv_raw, TRAIN_WEIGHT_CLIP[0], TRAIN_WEIGHT_CLIP[1])
        return w / w.mean()

    def _after_shift_drop(self, cfg: dict[str, Any]) -> None:
        """После принятия drop_shift: результаты с признаками сдвига не участвуют в бленде (иначе бленд по CV
        вернёт их обратно), а ключ сущности ищется заново без этих признаков."""
        dropped = set(cfg.get("drop_features") or [])
        if not dropped:
            return
        for name, r in list(self.results.items()):
            if r is self.best:
                continue
            if not dropped <= set(r.config.get("drop_features") or []):
                self.results.pop(name, None)
        if self.entity is not None and self.entity.key:
            try:
                raw = {_sanitize_name(c): c for c in self.feature_cols}
                excl = {raw.get(c, c) for c in dropped}
                cols = [c for c in self.feature_cols if c not in excl]
                ent = EntityEncoder(self.train, self.test, cols, self.y, self.spec.task_type, self.spec.time_col, self.n_classes,
                                    groups=self.dup_groups)
                key = ent.search_key()
                self.entity = ent if key else None
                self.profile["entity_key"] = key
            except Exception as e:  # noqa: BLE001
                LOG.warning("повторный поиск сущности не удался: %s", e)
                self.entity = None

    def model_factor(self, hid: str) -> float:
        """Поправка стоимости: гипотезы на текущей лучшей модели дороже, если это CatBoost/XGBoost."""
        if hid == "catboost" and self.n_classes > 2:
            return max(1.0, self.n_classes / 4.0)  # MultiClass в CatBoost дорожает примерно линейно по числу классов
        if hid in ("catboost", "xgboost", "lgb_full", "lgb_big", "lgb_dart_like", "lgb_tune", "extra_trees"):
            return 1.0
        m = self.best_cfg.get("model", "lgb") if self.best_cfg else "lgb"
        return {"cb": 2.5, "xgb": 1.5}.get(m, 1.0)

    def _protected_names(self) -> set[str]:
        """Результаты, которые нельзя выбрасывать: лучший, участники лучшего бленда, лучший в каждом семействе моделей."""
        keep: set[str] = set()
        if self.best is not None:
            keep.add(self.best.name)
            keep |= set((self.best.config.get("blend") or {}).keys())
        for fam in ("lgb", "xgb", "cb", "et", "linear"):
            fam_res = [r for r in self.results.values() if r.config.get("model") == fam and "blend" not in r.config]
            if fam_res:
                keep.add(min(fam_res, key=lambda r: r.score if self.spec.direction == "min" else -r.score).name)
        return keep

    def prune_results(self, keep: int = 16) -> None:
        """Держим в памяти только лучшие результаты (OOF+test у каждого), не трогая защищённые."""
        if len(self.results) <= keep:
            return
        protected = self._protected_names()
        ranked = sorted(self.results.values(), key=lambda r: r.score if self.spec.direction == "min" else -r.score)
        for r in ranked[keep:]:
            if r.name in protected:
                continue
            self.results.pop(r.name, None)

    def _family_close(self, fam: str, rel: float = 0.03) -> bool:
        """Семейство моделей стоит дополнительных сидов, только если его лучший результат не хуже общего
        лучшего более чем на rel (иначе сиды в бленд всё равно не попадут — время уходит зря)."""
        singles = [r for r in self.results.values() if "blend" not in r.config and np.isfinite(r.score)]
        fam_res = [r for r in singles if r.config.get("model") == fam]
        if not fam_res:
            return False
        if self.spec.direction == "min":
            return min(r.score for r in fam_res) <= min(r.score for r in singles) * (1 + rel)
        return max(r.score for r in fam_res) >= max(r.score for r in singles) * (1 - rel)

    def _best_cfg_of_family(self, fam: str) -> dict[str, Any] | None:
        fam_res = [r for r in self.results.values() if r.config.get("model") == fam and "blend" not in r.config
                   and "seeds" not in r.config and np.isfinite(r.score)]
        if not fam_res:
            return None
        best = min(fam_res, key=lambda r: r.score if self.spec.direction == "min" else -r.score)
        return dict(best.config)

    def run_hypothesis(self, hid: str) -> None:
        h = next((x for x in HYPOTHESES if x["id"] == hid), None)
        if h is None:
            return
        need = h["cost"] * self.t_full * 1.1 * self.model_factor(hid) * self.eval_seeds(hid)
        if not self.budget.has(need):
            LOG.info("пропуск %s: нужно ~%.0fs, осталось %.0fs", hid, need, self.budget.remaining_for_research())
            self.xlog.add({"name": hid, "status": "skipped", "note": f"нет времени: need={need:.0f}s"})
            return
        if hid == "lgb_tune":
            self.run_tuning()
            return
        if hid == "seeds":
            self.run_seeds()
            return
        cfg = self.cfg_for(hid)
        if cfg is None:
            return
        if cfg == self.best_cfg:
            LOG.info("пропуск %s: конфигурация совпадает с лучшей", hid)
            return
        limit = min(self.budget.remaining_for_research() * 0.6, max(need * 1.6, 120.0))
        LOG.info("=== гипотеза %s: %s (лимит %.0fs, %s)", hid, h["desc"], limit, mem_info())
        self.experiment(hid, cfg, time_limit=limit)
        self.tested.append(hid)

    # ------------------------------------------------------------- тюнинг
    def run_tuning(self, extra: bool = False, family: str = "lgb") -> None:
        """Подбор гиперпараметров Optuna для семейства lgb (на лучшей конфигурации) или xgb (на лучшей
        конфигурации XGBoost). Study продолжается между вызовами, пока базовая конфигурация не меняется."""
        try:
            import optuna

            optuna.logging.set_verbosity(optuna.logging.WARNING)
        except Exception:  # noqa: BLE001
            LOG.warning("optuna недоступна — пропуск тюнинга")
            return
        if family == "xgb":
            base = self._best_cfg_of_family("xgb")
            if base is None:
                return
        else:
            base = dict(self.best_cfg) if self.best_cfg else {"model": "lgb", "level": "base", "params": {}}
            if base.get("model") != "lgb":
                base["model"] = "lgb"
        base.pop("accept_tol", None)
        factor = 1.5 if family == "xgb" else 1.0
        total = min(self.budget.remaining_for_research() * (0.5 if extra else 0.4), max(4 * self.t_full * factor, 300.0))
        per_trial = max(1.2 * self.t_full * factor, 60.0)
        deadline = time.time() + total
        LOG.info("=== тюнинг %s%s: бюджет %.0fs, ~%.0fs на пробу", "XGBoost" if family == "xgb" else "LightGBM",
                 " (продолжение)" if extra else "", total, per_trial)
        spec = self.spec
        trial_no = {"n": 0}
        prefix = "xtune" if family == "xgb" else "tune"

        def objective(trial: "optuna.Trial") -> float:
            if family == "xgb":
                params = {
                    "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.1, log=True),
                    "max_depth": trial.suggest_int("max_depth", 4, 10),
                    "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 50.0, log=True),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
                    "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                    "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True),
                    "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
                    "n_estimators": 5000, "early_stopping": 100,
                }
            else:
                params = {
                    "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.1, log=True),
                    "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
                    "min_child_samples": trial.suggest_int("min_child_samples", 5, 200, log=True),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
                    "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                    "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True),
                    "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
                    "n_estimators": 5000, "early_stopping": 100,
                }
            trial_no["n"] += 1
            name = f"{prefix}_{trial_no['n']}"
            cfg = {**base, "params": params}
            res = self.experiment(name, cfg, time_limit=min(per_trial, max(30.0, deadline - time.time())))
            if res is None:
                return float("inf") if spec.direction == "min" else float("-inf")
            return res.score

        sig = family + json.dumps({k: v for k, v in base.items() if k not in ("params", "seed")}, sort_keys=True, default=str)
        studies = getattr(self, "_studies", {})
        study = studies.get(family)
        if study is None or studies.get(family + "_sig") != sig:
            study = optuna.create_study(direction="minimize" if spec.direction == "min" else "maximize",
                                        sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=4))
            studies[family], studies[family + "_sig"] = study, sig
            self._studies = studies
            # стартовая точка — текущие лучшие параметры
            bp = base.get("params", {})
            try:
                if family == "xgb":
                    study.enqueue_trial({"learning_rate": bp.get("learning_rate", 0.05), "max_depth": int(bp.get("max_depth", 7)),
                                         "min_child_weight": max(1.0, float(bp.get("min_child_weight", 1))),
                                         "colsample_bytree": bp.get("colsample_bytree", 0.8), "subsample": bp.get("subsample", 0.8),
                                         "reg_lambda": bp.get("reg_lambda", 1.0), "reg_alpha": max(1e-3, bp.get("reg_alpha", 1e-3))})
                else:
                    study.enqueue_trial({"learning_rate": bp.get("learning_rate", 0.03), "num_leaves": bp.get("num_leaves", 63),
                                         "min_child_samples": bp.get("min_child_samples", 20), "colsample_bytree": bp.get("colsample_bytree", 0.8),
                                         "subsample": bp.get("subsample", 0.8), "reg_lambda": bp.get("reg_lambda", 1.0), "reg_alpha": max(1e-3, bp.get("reg_alpha", 1e-3))})
            except Exception:  # noqa: BLE001
                pass
        trial_no["n"] = len(study.trials)
        try:
            study.optimize(objective, timeout=total, n_trials=30, gc_after_trial=True)
        except Exception as e:  # noqa: BLE001
            LOG.warning("тюнинг прерван: %s", e)
        LOG.info("тюнинг %s завершён: %d проб, лучший %s", family, trial_no["n"], self.best.score if self.best else None)
        self.tested.append("lgb_tune" if family == "lgb" else "xgb_tune")

    @staticmethod
    def _cfg_sig(cfg: dict[str, Any]) -> str:
        return json.dumps({k: v for k, v in cfg.items() if k not in ("seed", "seeds", "blend")}, sort_keys=True, default=str)

    def run_seeds(self, seeds: tuple[int, ...] = (7, 2024), cfg: dict[str, Any] | None = None) -> None:
        if self.best is None or not self.best_cfg:
            return
        base = dict(cfg) if cfg else dict(self.best_cfg)
        base.pop("seed", None)
        if base.get("model") not in ("lgb", "xgb", "cb"):
            return
        sig = self._cfg_sig(base)
        for s in seeds:
            need = 1.1 * self.t_full * (2.5 if base.get("model") == "cb" else 1.0)
            if not self.budget.has(need):
                break
            name = f"seed_{base.get('model', 'lgb')}_{s}"
            if name in self.results:
                continue
            cfg_s = {**base, "seed": s}
            limit = min(self.budget.remaining_for_research() * 0.5, need * 1.5)
            self.experiment(name, cfg_s, time_limit=limit)
        # усредняем все результаты с той же конфигурацией (разные сиды)
        same = [r for r in self.results.values() if "blend" not in r.config and "seeds" not in r.config
                and self._cfg_sig(r.config) == sig and np.isfinite(r.score)]
        if len(same) > 1:
            oof = np.mean([r.oof for r in same], axis=0)
            sc = masked_score(self.spec, self.y, oof, self.score_weight)
            names = [r.name for r in same]
            LOG.info("усреднение по сидам %s: %.5f", names, sc)
            best_single = min(same, key=lambda r: r.score if self.spec.direction == "min" else -r.score)
            if is_better(self.spec, sc, best_single.score):
                avg_name = f"seed_avg_{base.get('model', 'lgb')}"
                res = CVResult(name=avg_name, oof=oof, test_pred=np.mean([r.test_pred for r in same], axis=0), fold_scores=[],
                               score=sc, elapsed=0.0, config={**base, "seeds": names})
                old_avg = self.results.get(avg_name)
                if old_avg is not None and not is_better(self.spec, sc, old_avg.score):
                    return  # прежнее усреднение (по уже вытесненным из памяти сидам) было не хуже — оставляем его
                self.results[avg_name] = res
                if is_better(self.spec, sc, self.best.score):
                    self.best = res
                    self.xlog.add({"name": "seed_avg", "status": "ok", "score": sc, "improved": True, "config": res.config})
                    self.write_best("seed_avg")
        self.tested.append("seeds")

    # ------------------------------------------------------------- блендинг
    def run_blend(self) -> None:
        cands = [r for r in self.results.values() if np.isfinite(r.score) and not r.name.startswith("baseline_linear")
                 and "blend" not in r.config]
        if self.best is None or len(cands) < 2:
            return
        m = oof_mask(cands[0].oof)
        y_m = self.y[m]
        w_m = None if self.score_weight is None else self.score_weight[m]
        # отбираем до 6 лучших различных результатов
        cands.sort(key=lambda r: r.score if self.spec.direction == "min" else -r.score)
        protected = self._protected_names()
        top = cands[:8]
        for r in cands[8:]:
            if r.name in protected:
                top.append(r)
        cands = top
        spec = self.spec
        oofs = [c.oof for c in cands]
        tests = [c.test_pred for c in cands]
        k = len(cands)
        w = np.zeros(k)
        w[0] = 1.0
        best_s = cands[0].score
        grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
        for _ in range(3):
            improved = False
            for j in range(k):
                cur = w[j]
                best_v = cur
                for g in grid:
                    w[j] = g
                    if w.sum() <= 0:
                        continue
                    blend = sum(wi * o[m] for wi, o in zip(w, oofs)) / w.sum()
                    s = score(spec, y_m, blend, w_m)
                    if is_better(spec, s, best_s, 1e-5):
                        best_s, best_v, improved = s, g, True
                w[j] = best_v
            if not improved:
                break
        if w.sum() <= 0:
            return
        w = w / w.sum()
        LOG.info("бленд: %s -> %s=%.5f (лучший одиночный %.5f)", {c.name: round(float(x), 2) for c, x in zip(cands, w) if x > 0},
                 spec.metric, best_s, cands[0].score)
        if is_better(spec, best_s, self.best.score, 1e-5):
            oof = sum(wi * o for wi, o in zip(w, oofs))
            tp = sum(wi * t for wi, t in zip(w, tests))
            res = CVResult(name="blend", oof=oof, test_pred=tp, fold_scores=[], score=best_s, elapsed=0.0,
                           config={"blend": {c.name: float(x) for c, x in zip(cands, w) if x > 0}})
            self.results["blend"] = res
            self.best = res
            self.xlog.add({"name": "blend", "status": "ok", "score": best_s, "improved": True, "config": res.config})
            self.write_best("blend")

    def run_class_weight_tuning(self) -> None:
        if self.best is None or self.spec.task_type == REGRESSION or self.best.oof.ndim != 2:
            return
        if self.spec.metric not in LABEL_METRICS or self.spec.proba_columns:
            return
        if self.cw_for == self.best.name:
            return
        m = oof_mask(self.best.oof)
        sw = None if self.score_weight is None else self.score_weight[m]
        fold_id = np.full(len(self.y), -1)
        for i, (_, va) in enumerate(self.folds):
            fold_id[va] = i
        # множители подбираются на одной половине фолдов и проверяются на другой: подгонка по 10 классам × сетке
        # легко даёт +0.01 на OOF, которых нет на тесте
        w, s, gain = tune_class_weights_cv(self.spec, self.y[m], self.best.oof[m], fold_id[m], sample_weight=sw,
                                           clip=CLASS_WEIGHT_CLIP)
        if w is not None and is_better(self.spec, s, self.best.score, 1e-4):
            self.class_weights, self.cw_for = w, self.best.name
            self.xlog.add({"name": "class_weight_tuning", "status": "ok", "score": s, "improved": True,
                           "config": {"for": self.best.name, "weights": np.round(w, 3).tolist(), "cv_gain": round(gain, 5)}})
        else:
            self.class_weights, self.cw_for = None, None
            self.xlog.add({"name": "class_weight_tuning", "status": "rejected", "score": s, "note": f"cv_gain={gain:+.5f}"})
        self.apply_prior_shift()
        self.run_group_split_tuning()
        self.write_best("class_weights")

    def run_group_split_tuning(self) -> None:
        """Деление блоков одинаковых строк теста между классами (Macro F1): параметры по OOF лучшей модели
        с перекрёстной проверкой по половинам групп дубликатов train."""
        self.group_split, self.group_split_for = None, None
        if not GROUP_SPLIT or self.best is None or self.test_groups is None or self.dup_groups is None:
            return
        if self.spec.task_type == REGRESSION or self.best.oof.ndim != 2:
            return
        if self.spec.metric not in LABEL_METRICS or self.spec.proba_columns:
            return
        try:
            m = oof_mask(self.best.oof)
            sw = None if self.score_weight is None else self.score_weight[m]
            cw = self.class_weights if (self.class_weights is not None and self.cw_for == self.best.name) else None
            prm, s, gain, cross = tune_group_split(self.spec, self.y[m], self.best.oof[m], self.dup_groups[m],
                                                   sample_weight=sw, class_weights=cw)
            if prm is not None:
                self.group_split, self.group_split_for = prm, self.best.name
                LOG.info(">>> ПРИНЯТО деление блоков дубликатов %s: %s %.5f (выигрыш %+.5f, перекрёстно %s)",
                         prm, self.spec.metric, s, gain, [round(g, 5) for g in cross])
                self.xlog.add({"name": "group_split", "status": "ok", "score": s, "improved": True,
                               "config": {"for": self.best.name, "params": list(prm), "cv_gain": round(gain, 5),
                                          "cross": [round(g, 5) for g in cross]}})
            else:
                self.xlog.add({"name": "group_split", "status": "rejected", "score": s,
                               "note": f"gain={gain:+.5f} cross={[round(g, 5) for g in cross]}"})
        except Exception as e:  # noqa: BLE001
            LOG.warning("деление блоков дубликатов не удалось: %s", e)

    def _quick_unweighted_test_proba(self) -> np.ndarray | None:
        """Быстрая модель без весов классов на всём train: её вероятности на тесте нужны для оценки долей классов."""
        try:
            import lightgbm as lgb

            X, Xt = self.features(self.best_cfg.get("level", "base") if self.best_cfg else "base")
            drop = [_sanitize_name(c) for c in (self.best_cfg.get("drop_features") or [])] if self.best_cfg else []
            if drop:
                X, Xt = X.drop(columns=drop, errors="ignore"), Xt.drop(columns=drop, errors="ignore")
            clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.08, num_leaves=63, subsample=0.8, subsample_freq=1,
                                     colsample_bytree=0.8, verbose=-1, n_jobs=self.n_jobs, random_state=42)
            clf.fit(X, self.y)
            proba = np.asarray(clf.predict_proba(Xt), dtype=float)
            if proba.shape[1] != self.n_classes:
                return None
            return proba
        except Exception as e:  # noqa: BLE001
            LOG.warning("быстрая модель для оценки долей классов не удалась: %s", e)
            return None

    def apply_prior_shift(self) -> None:
        """Сдвиг долей классов между train и тестом (label shift): оцениваем доли в тесте EM-алгоритмом по
        вероятностям лучшей модели и наполовину (корень из отношения) корректируем множители классов."""
        if self.best is None or self.spec.task_type == REGRESSION or self.best.test_pred.ndim != 2:
            return
        if self.spec.metric not in LABEL_METRICS or self.spec.proba_columns:
            return
        try:
            prior_tr = np.bincount(self.y, minlength=self.n_classes) / len(self.y)
            proba_te = self._quick_unweighted_test_proba()
            if proba_te is None:
                return
            prior_te = estimate_test_priors(proba_te, prior_tr)
            soft = proba_te.mean(axis=0)
            # защита от вырождения EM: оценка не может уходить от train-долей больше чем в 5 раз и от «мягких» долей — в 3 раза
            prior_te = np.clip(prior_te, prior_tr / 5, prior_tr * 5)
            prior_te = np.clip(prior_te, soft / 3, soft * 3)
            prior_te = prior_te / prior_te.sum()
            ratio = prior_te / np.clip(prior_tr, 1e-9, None)
            LOG.info("оценка долей классов в тесте (EM): %s", {str(c): round(float(p), 4) for c, p in zip(self.classes, prior_te)})
            self.profile["test_prior_est"] = {str(c): round(float(p), 4) for c, p in zip(self.classes, prior_te)}
            if ratio.max() < 1.5 and ratio.min() > 1 / 1.5:
                LOG.info("доли классов в тесте близки к train — коррекция не нужна")
                return
            if not APPLY_PRIOR_SHIFT:
                # оценка долей по модели ненадёжна при сдвиге признаков (проверено сабмитом: коррекция ухудшила Macro F1)
                LOG.info("коррекция долей классов отключена — только диагностика")
                return
            adj = np.clip(np.sqrt(ratio), 0.5, 2.0)
            base_w = self.class_weights if (self.class_weights is not None and self.cw_for == self.best.name) else np.ones(self.n_classes)
            self.class_weights, self.cw_for = base_w * adj, self.best.name
            LOG.info("коррекция на сдвиг долей классов: множители %s", np.round(adj, 2).tolist())
            self.xlog.add({"name": "prior_shift", "status": "ok", "config": {"adj": np.round(adj, 3).tolist()}})
        except Exception as e:  # noqa: BLE001
            LOG.warning("коррекция сдвига долей классов не удалась: %s", e)

    # ------------------------------------------------------------- главный цикл
    def run(self) -> None:
        self.prepare()
        self.run_baseline()
        if self.best is None:
            raise RuntimeError("ни один baseline не обучился")
        ok, order = safe_call("plan", self.plan)
        if not ok or not isinstance(order, list):
            order = list(DEFAULT_ORDER[self.spec.task_type])
        LOG.info("план гипотез: %s", order)
        done = 0
        queue = list(order)
        while queue:
            if not self.budget.has(0.8 * self.t_full):
                LOG.info("бюджет исчерпан, прекращаю исследования (%s)", self.budget)
                break
            hid = queue.pop(0)
            safe_call(f"hypothesis:{hid}", self.run_hypothesis, hid)
            done += 1
            if done % 3 == 0 and len(queue) > 1:
                ok, q = safe_call("replan", self.replan, queue)
                if ok and isinstance(q, list):
                    queue = q
        safe_call("blend", self.run_blend)
        safe_call("class_weight_tuning", self.run_class_weight_tuning)
        safe_call("write_final", self.write_best, "after_plan")
        safe_call("extra_time", self.run_extra_time)
        safe_call("blend", self.run_blend)
        safe_call("class_weight_tuning", self.run_class_weight_tuning)
        safe_call("write_final", self.write_best, "final")
        safe_call("explain", self.explain)

    def run_extra_time(self) -> None:
        """Пока остаётся время: тюнинг LightGBM, новые сиды для лучшей конфигурации каждого семейства моделей, бленд."""
        rounds = 0
        stale = 0
        slow_done: set[str] = set()
        # число раундов ограничено только бюджетом времени (память: prune_results держит ≤16 результатов);
        # на платформе регрессия раньше заканчивала за ~час из трёх — остаток времени пропадал
        v7_mode = self.refit_full and EXTRA_TIME_V7_FOR_TIME_CV
        max_rounds = 24 if REG_V5_COMPAT else (48 if v7_mode else 400)
        if v7_mode:
            LOG.info("добор времени в режиме v7 (валидация по времени): до %d раундов, тюнинг только пока есть улучшения", max_rounds)
        while self.budget.has(2.0 * self.t_full) and rounds < max_rounds:
            rounds += 1
            before = self.best.score if self.best else None
            LOG.info("=== добор времени, раунд %d (%s)", rounds, self.budget)
            # пока есть улучшения: нечётные раунды — тюнинг LightGBM, чётные — тюнинг XGBoost (если он есть);
            # когда улучшений давно нет — тюнинг продолжается реже (каждый 8-й раунд, семейства по очереди);
            # в режиме v7 при застое тюнинг не возобновляется
            if stale < 3:
                fam_t = "lgb" if rounds % 2 == 1 else "xgb"
            elif rounds % 8 == 0 and not v7_mode:
                fam_t = "lgb" if (rounds // 8) % 2 == 1 else "xgb"
            else:
                fam_t = None
            if fam_t == "lgb" and self.budget.has(3.0 * self.t_full):
                safe_call("extra_tuning", self.run_tuning, True)
            elif fam_t == "xgb" and not REG_V5_COMPAT and self.budget.has(4.5 * self.t_full) \
                    and self._best_cfg_of_family("xgb") is not None:
                safe_call("extra_tuning_xgb", self.run_tuning, True, "xgb")
            if stale >= 3:
                # улучшений давно нет — пробуем «медленные» версии лучших моделей (меньший шаг, больше деревьев)
                for fam in ("lgb", "xgb"):
                    cfg = self._best_cfg_of_family(fam)
                    n_s = self.eval_seeds(f"slow_{fam}")
                    if cfg is None or fam in slow_done or not self.budget.has(4.0 * self.t_full * n_s):
                        continue
                    slow_done.add(fam)
                    pr = dict(cfg.get("params", {}))
                    pr["learning_rate"] = max(0.005, pr.get("learning_rate", 0.05) / 2)
                    pr["n_estimators"] = int(pr.get("n_estimators", 3000) * 2)
                    pr["early_stopping"] = max(200, pr.get("early_stopping", 100))
                    limit = min(self.budget.remaining_for_research() * 0.5, 4.0 * self.t_full * n_s)
                    safe_call(f"slow_{fam}", self.experiment, f"slow_{fam}", {**cfg, "params": pr}, limit)
            for fam in ("lgb", "xgb", "cb"):
                cfg = self._best_cfg_of_family(fam)
                if cfg is None or not self.budget.has(2.0 * self.t_full) or (not v7_mode and not self._family_close(fam)):
                    continue
                safe_call(f"extra_seeds_{fam}", self.run_seeds, (100 + rounds,), cfg)
            safe_call("extra_blend", self.run_blend)
            if self.best is not None and before is not None and not is_better(self.spec, self.best.score, before, 1e-6):
                stale += 1
            else:
                stale = 0

    def explain(self) -> None:
        summary = {"task": self.spec.describe(), "best": self.best.name if self.best else None,
                   "best_score": self.best.score if self.best else None, "best_config": self.best.config if self.best else None,
                   "experiments": self.xlog.summary(40), "elapsed_sec": round(self.budget.elapsed()),
                   "llm": llm.usage_summary()}
        try:
            (self.spec.task_dir / "_agent_work" / "summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
        ans = llm.ask_json("explain", "Ты ML-инженер. Кратко (3-5 предложений, по-русски) объясни итоговое решение и что сработало. "
                           "Верни JSON {\"explanation\": \"...\"}.",
                           json.dumps(summary, ensure_ascii=False, default=str)[:5000],
                           mock_answer={"explanation": "mock: лучшая модель выбрана по CV, бленд применён при улучшении."}, max_tokens=400)
        if ans and ans.get("explanation"):
            LOG.info("объяснение LLM: %s", str(ans["explanation"])[:800])
        LOG.info("ИТОГ: %s | best=%s %s=%.5f | %s", self.spec.describe(), self.best.name if self.best else None,
                 self.spec.metric, self.best.score if self.best else float("nan"), llm.usage_summary())
