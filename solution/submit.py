"""Формирование submission.csv строго по sample_submission / test.csv."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from common import LOG
from task_parser import BINARY, REGRESSION, TaskSpec


def write_submission(spec: TaskSpec, test: pd.DataFrame, pred: np.ndarray, sample: pd.DataFrame | None,
                     classes: list | None, class_weights: np.ndarray | None = None, tag: str = "",
                     clip_range: tuple[float, float] | None = None) -> Path:
    """pred: регрессия — (n,), классификация — вероятности (n,k). Пишет task_dir/submission.csv атомарно.
    clip_range — диапазон таргета train: регрессионные предсказания обрезаются до него (защита от выбросов/отрицательных)."""
    out_path = spec.task_dir / "submission.csv"
    n = len(test)
    if spec.task_type == REGRESSION:
        values = np.asarray(pred, dtype=float).ravel()
        if len(values) != n:
            raise ValueError(f"размер предсказаний {len(values)} != {n}")
        values = np.where(np.isfinite(values), values, np.nanmedian(values[np.isfinite(values)]) if np.isfinite(values).any() else 0.0)
        if clip_range is not None:
            lo, hi = clip_range
            n_clip = int(((values < lo) | (values > hi)).sum())
            if n_clip:
                LOG.info("клиппинг %d предсказаний в диапазон [%.4g, %.4g]", n_clip, lo, hi)
            values = np.clip(values, lo, hi)
    else:
        proba = np.asarray(pred, dtype=float)
        sample_is_text = sample is not None and len(sample.columns) >= 2 and not pd.api.types.is_numeric_dtype(sample.iloc[:, 1])
        want_proba = (spec.task_type == BINARY and proba.ndim == 2 and spec.metric in ("roc_auc", "pr_auc", "logloss")
                      and not sample_is_text)
        if want_proba:
            # для AUC/logloss платформа ждёт вероятность положительного класса (classes[1] при сортировке 0<1, no<yes)
            values = np.clip(proba[:, 1], 0.0, 1.0)
            LOG.info("бинарная задача с метрикой %s: пишу вероятности класса %r", spec.metric, classes[1] if classes else 1)
        else:
            if proba.ndim == 1:
                idx = proba.astype(int)
            else:
                if class_weights is not None:
                    proba = proba * class_weights[None, :]
                idx = proba.argmax(axis=1)
            if len(idx) != n:
                raise ValueError(f"размер предсказаний {len(idx)} != {n}")
            values = np.asarray(classes, dtype=object)[idx]
            # целочисленные метки (0/1) не должны превращаться в 0.0/1.0 из-за NaN в train
            if sample is not None and len(sample.columns) >= 2 and pd.api.types.is_integer_dtype(sample.iloc[:, 1]):
                try:
                    values = pd.to_numeric(pd.Series(values)).round().astype("int64").values
                except Exception:  # noqa: BLE001
                    pass
    id_col = spec.id_col
    sub_cols = list(sample.columns) if sample is not None and len(sample.columns) >= 2 else [id_col or "id", spec.target_col]
    sub_id_col, sub_tgt_col = sub_cols[0], sub_cols[1]
    if id_col and id_col in test.columns:
        ids = test[id_col].values
    elif sample is not None and len(sample) == n:
        ids = sample[sub_id_col].values
    else:
        ids = np.arange(n)
    sub = pd.DataFrame({sub_id_col: ids, sub_tgt_col: values})
    # если sample_submission задаёт другой порядок id — выравниваем по нему
    if sample is not None and len(sample) == n and sub_id_col in sample.columns:
        try:
            if not np.array_equal(sample[sub_id_col].values, ids):
                LOG.warning("порядок id в sample_submission отличается от test.csv — выравниваю по sample")
                sub = sub.set_index(sub_id_col).reindex(sample[sub_id_col].values).reset_index()
                if sub[sub_tgt_col].isna().any():
                    LOG.warning("после выравнивания есть пропуски — возвращаю порядок test.csv")
                    sub = pd.DataFrame({sub_id_col: ids, sub_tgt_col: values})
        except Exception as e:  # noqa: BLE001
            LOG.warning("выравнивание по sample не удалось: %s", e)
    # типы
    if spec.task_type == REGRESSION and sample is not None and pd.api.types.is_integer_dtype(sample[sub_tgt_col]) \
            and np.allclose(sub[sub_tgt_col], np.round(sub[sub_tgt_col]), atol=1e-6):
        sub[sub_tgt_col] = np.round(sub[sub_tgt_col]).astype(int)
    tmp = out_path.with_suffix(".tmp")
    sub.to_csv(tmp, index=False, encoding="utf-8")
    tmp.replace(out_path)
    LOG.info("submission.csv записан (%s): %d строк, колонки %s%s", tag, len(sub), list(sub.columns),
             "" if spec.task_type != REGRESSION else f", mean={float(np.mean(values)):.4g}")
    return out_path
