"""Универсальный препроцессинг: типы колонок, категории, даты, текст, пропуски, варианты признаков.

Основной объект — FeatureBuilder: один раз анализирует train+test, затем строит матрицы признаков
нужного "уровня" (base / fe1 / fe2). Категории кодируются как pandas.Categorical с общими кодами
train/test — так LightGBM/XGBoost работают нативно, CatBoost получает строки.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from common import LOG

NA_TOKEN = "__NA__"
RARE_TOKEN = "__RARE__"
MAX_CAT_LEVELS = 1000  # категории с большим числом уровней: редкие уровни объединяются (защита от переобучения/памяти)
TEXT_SVD_DIM = 32  # тем TF-IDF → SVD на текстовую колонку (20 Newsgroups в чужом зоопарке: macro F1 0.33 → 0.86)


def _looks_like_row_id(name: str, s: pd.Series, t: pd.Series) -> bool:
    """Целая колонка, уникальная в каждой строке train (и test): номер строки/ключ, а не признак."""
    try:
        if not pd.api.types.is_integer_dtype(s) and not (pd.api.types.is_float_dtype(s) and np.allclose(s.dropna(), np.round(s.dropna()))):
            return False
        n = int(s.notna().sum())
        if n < 100 or s.nunique(dropna=True) != n:
            return False
        if t.notna().sum() >= 20 and t.nunique(dropna=True) < 0.9 * t.notna().sum():
            return False
        if re.search(r"(^|_)(id|idx|index|key|row|rownum|number|num|№)($|_)", str(name), flags=re.I):
            return True
        v = s.dropna().astype(float)
        return bool(v.max() - v.min() + 1 <= 1.05 * n)  # значения идут подряд — порядковый номер
    except Exception:  # noqa: BLE001
        return False


@dataclass
class ColumnTypes:
    numeric: list[str] = field(default_factory=list)
    categorical: list[str] = field(default_factory=list)
    datetime: list[str] = field(default_factory=list)
    text: list[str] = field(default_factory=list)
    dropped: dict[str, str] = field(default_factory=dict)


def _try_datetime(s: pd.Series) -> pd.Series | None:
    if not pd.api.types.is_object_dtype(s) and not pd.api.types.is_string_dtype(s):
        return None
    sample = s.dropna().astype(str).head(200)
    if sample.empty:
        return None
    if not sample.str.contains(r"\d{4}-\d{2}-\d{2}|\d{2}[./]\d{2}[./]\d{4}|\d{4}/\d{2}/\d{2}", regex=True).mean() > 0.8:
        return None
    try:
        parsed = _to_dt(s)
        if parsed.notna().mean() > 0.8:
            return parsed
    except Exception:  # noqa: BLE001
        return None
    return None


def _to_dt(s: pd.Series) -> pd.Series:
    """Парсинг дат без часового пояса (tz-aware и смешанные смещения приводятся к naive UTC)."""
    parsed = pd.to_datetime(s, errors="coerce", utc=True)
    return parsed.dt.tz_localize(None)


def _sanitize_name(c: str) -> str:
    return re.sub(r"[^0-9a-zA-Z_]+", "_", str(c))


def detect_types(train: pd.DataFrame, test: pd.DataFrame, feature_cols: list[str],
                 cat_hint: list[str]) -> ColumnTypes:
    ct = ColumnTypes()
    n = len(train)
    for c in feature_cols:
        s = train[c]
        nun = s.nunique(dropna=True)
        if nun <= 1 and test[c].nunique(dropna=True) <= 1:
            ct.dropped[c] = "constant"
            continue
        if c in cat_hint:
            ct.categorical.append(c)
            continue
        if pd.api.types.is_bool_dtype(s):
            ct.numeric.append(c)
            continue
        if pd.api.types.is_numeric_dtype(s):
            if _looks_like_row_id(c, s, test[c]):
                ct.dropped[c] = "id-like"
                continue
            ct.numeric.append(c)
            continue
        dt = _try_datetime(s)
        if dt is not None:
            ct.datetime.append(c)
            continue
        # строки: текст или категория
        ss = s.dropna().astype(str)
        avg_len = ss.str.len().mean() if len(ss) else 0
        avg_words = ss.str.split().str.len().mean() if len(ss) else 0
        if avg_words >= 3 and avg_len >= 20 and (nun > 0.3 * n or nun > 200):
            ct.text.append(c)
        elif nun > 0.9 * n and avg_len > 8:
            ct.dropped[c] = "high-cardinality id-like"
        else:
            ct.categorical.append(c)
    return ct


def _drop_duplicate_columns(df: pd.DataFrame, cols: list[str]) -> list[str]:
    """Возвращает список колонок-дубликатов (идентичных другой колонке)."""
    dups = []
    seen: dict[int, list[str]] = {}
    for c in cols:
        try:
            h = int(pd.util.hash_pandas_object(df[c], index=False).sum())
        except Exception:  # noqa: BLE001
            continue
        if h in seen:
            for other in seen[h]:
                if df[c].equals(df[other]):
                    dups.append(c)
                    break
            else:
                seen[h].append(c)
        else:
            seen[h] = [c]
    return dups


class FeatureBuilder:
    def __init__(self, train: pd.DataFrame, test: pd.DataFrame, feature_cols: list[str],
                 cat_hint: list[str], target: pd.Series | None = None):
        self.types = detect_types(train, test, feature_cols, cat_hint)
        dups = _drop_duplicate_columns(train, self.types.numeric + self.types.categorical)
        for c in dups:
            self.types.dropped[c] = "duplicate"
            if c in self.types.numeric:
                self.types.numeric.remove(c)
            if c in self.types.categorical:
                self.types.categorical.remove(c)
        # утечка: признак полностью совпадает с таргетом
        if target is not None:
            for c in list(self.types.numeric):
                try:
                    if train[c].equals(target) or (train[c].nunique() > 1 and abs(np.corrcoef(
                            train[c].fillna(0).astype(float), target.astype(float))[0, 1]) > 0.9999):
                        self.types.dropped[c] = "leak(==target)"
                        self.types.numeric.remove(c)
                except Exception:  # noqa: BLE001
                    pass
        self.cat_levels: dict[str, list[str]] = {}
        self.capped: dict[str, set[str]] = {}
        for c in self.types.categorical:
            vals = pd.concat([train[c], test[c]])
            vals = vals.where(vals.notna(), NA_TOKEN).astype(str).str.strip()
            levels = vals.value_counts().index.tolist()
            if len(levels) > MAX_CAT_LEVELS:
                levels = levels[:MAX_CAT_LEVELS] + [RARE_TOKEN]
                self.capped[c] = set(levels)
            self.cat_levels[c] = levels
        self.cat_counts: dict[str, pd.Series] = {}
        self.n_train = len(train)
        # текст: TF-IDF (слова и биграммы) → SVD, обучение на train+test без таргета
        self.text_svd: dict[str, tuple[Any, Any]] = {}
        for c in self.types.text:
            try:
                from sklearn.decomposition import TruncatedSVD
                from sklearn.feature_extraction.text import TfidfVectorizer

                docs = pd.concat([train[c], test[c]]).fillna("").astype(str)
                fit_docs = docs if len(docs) <= 300_000 else docs.sample(300_000, random_state=0)
                vec = TfidfVectorizer(max_features=50_000, min_df=2, ngram_range=(1, 2), sublinear_tf=True, dtype=np.float32)
                M = vec.fit_transform(fit_docs)
                k = int(min(TEXT_SVD_DIM, M.shape[1] - 1))
                if k >= 2:
                    svd = TruncatedSVD(n_components=k, random_state=0).fit(M)
                    self.text_svd[c] = (vec, svd)
                    LOG.info("текст %s: словарь %d, SVD %d компонент", c, M.shape[1], k)
            except Exception as e:  # noqa: BLE001
                LOG.warning("TF-IDF/SVD для %s не удался: %s", c, e)
        LOG.info("типы: numeric=%d categorical=%d datetime=%d text=%d dropped=%d %s",
                 len(self.types.numeric), len(self.types.categorical), len(self.types.datetime),
                 len(self.types.text), len(self.types.dropped), list(self.types.dropped.items())[:5])
        # частоты категорий по train+test (без таргета, утечки нет)
        for c in self.types.categorical:
            vals = pd.concat([train[c], test[c]])
            vals = vals.where(vals.notna(), NA_TOKEN).astype(str).str.strip()
            self.cat_counts[c] = vals.value_counts()
        self.high_card = [c for c in self.types.categorical if len(self.cat_levels[c]) > 50]

    # ------------------------------------------------------------ базовые матрицы
    def _cat_series(self, s: pd.Series, c: str) -> pd.Series:
        v = s.where(s.notna(), NA_TOKEN).astype(str).str.strip()
        if c in self.capped:
            v = v.where(v.isin(self.capped[c]), RARE_TOKEN)
        return pd.Series(pd.Categorical(v, categories=self.cat_levels[c]), index=s.index)

    def build(self, df: pd.DataFrame, level: str = "base") -> pd.DataFrame:
        """level: base | fe1 | fe2 (каждый следующий включает предыдущий)."""
        out: dict[str, Any] = {}
        for c in self.types.numeric:
            s = df[c]
            if pd.api.types.is_bool_dtype(s):
                s = s.astype(float)
            out[c] = pd.to_numeric(s, errors="coerce").astype("float32")
        for c in self.types.categorical:
            out[c] = self._cat_series(df[c], c)
        for c in self.types.datetime:
            try:
                dt = _to_dt(df[c])
                out[f"{c}__year"] = dt.dt.year.astype("float32")
                out[f"{c}__month"] = dt.dt.month.astype("float32")
                out[f"{c}__day"] = dt.dt.day.astype("float32")
                out[f"{c}__dow"] = dt.dt.dayofweek.astype("float32")
                out[f"{c}__ts"] = ((dt - pd.Timestamp("1970-01-01")).dt.total_seconds() / 86400.0).astype("float32")
                if (dt.dt.hour.fillna(0) != 0).any():
                    out[f"{c}__hour"] = dt.dt.hour.astype("float32")
            except Exception as e:  # noqa: BLE001
                LOG.warning("datetime-колонка %s пропущена: %s", c, e)
        for c in self.types.text:
            s = df[c].fillna("").astype(str)
            out[f"{c}__len"] = s.str.len().astype("float32")
            out[f"{c}__words"] = s.str.split().str.len().astype("float32")
            out[f"{c}__digits"] = s.str.count(r"\d").astype("float32")
            out[f"{c}__upper"] = s.str.count(r"[A-ZА-Я]").astype("float32")
            if c in self.text_svd:
                try:
                    vec, svd = self.text_svd[c]
                    Z = svd.transform(vec.transform(s)).astype("float32")
                    for i in range(Z.shape[1]):
                        out[f"{c}__svd{i}"] = Z[:, i]
                except Exception as e:  # noqa: BLE001
                    LOG.warning("SVD-признаки текста %s не построены: %s", c, e)
        X = pd.DataFrame(out, index=df.index)
        if level in ("fe1", "fe2"):
            X = self._add_fe1(X, df)
        if level == "fe2":
            X = self._add_fe2(X)
        return X

    def _add_fe1(self, X: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
        add: dict[str, Any] = {}
        num = [c for c in self.types.numeric if c in X.columns]
        if num:
            na = X[num].isna()
            add["__n_missing"] = na.sum(axis=1).astype("float32")
            for c in num:
                share = float(na[c].mean()) if len(na) else 0.0
                if 0.01 < share < 0.99:
                    add[f"{c}__isna"] = na[c].astype("float32")
        for c in self.types.categorical:
            v = df[c].where(df[c].notna(), NA_TOKEN).astype(str).str.strip()
            add[f"{c}__cnt"] = v.map(self.cat_counts[c]).fillna(0).astype("float32")
        if add:
            X = pd.concat([X, pd.DataFrame(add, index=X.index)], axis=1)
        return X

    def set_important(self, names: list[str]) -> None:
        """names могут быть очищенными (sanitize_columns) — сопоставляем с исходными числовыми колонками."""
        by_clean = {_sanitize_name(c): c for c in self.types.numeric}
        by_clean.update({c: c for c in self.types.numeric})
        self.important = [by_clean[n] for n in names if n in by_clean][:8]

    def _add_fe2(self, X: pd.DataFrame) -> pd.DataFrame:
        imp = getattr(self, "important", None) or [c for c in self.types.numeric][:6]
        imp = [c for c in imp if c in X.columns][:6]
        add: dict[str, Any] = {}
        for i in range(len(imp)):
            for j in range(i + 1, len(imp)):
                a, b = X[imp[i]].astype("float64"), X[imp[j]].astype("float64")
                add[f"{imp[i]}__x__{imp[j]}"] = (a * b).astype("float32")
                with np.errstate(divide="ignore", invalid="ignore"):
                    r = a / b.replace(0, np.nan)
                add[f"{imp[i]}__div__{imp[j]}"] = r.replace([np.inf, -np.inf], np.nan).astype("float32")
                add[f"{imp[i]}__minus__{imp[j]}"] = (a - b).astype("float32")
        # групповые статистики: среднее важного числового по категории (без таргета → без утечки)
        for c in self.types.categorical[:3]:
            for n in imp[:2]:
                key = X[c].astype(str)
                grp = X[n].groupby(key).transform("mean")
                add[f"{n}__mean_by__{c}"] = grp.astype("float32")
                add[f"{n}__dev_by__{c}"] = (X[n] - grp).astype("float32")
        if add:
            X = pd.concat([X, pd.DataFrame(add, index=X.index)], axis=1)
        return X

    def cat_cols(self, X: pd.DataFrame) -> list[str]:
        return [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)]


def sanitize_columns(X: pd.DataFrame) -> pd.DataFrame:
    """LightGBM не любит спецсимволы в именах колонок."""
    new = []
    seen: set[str] = set()
    for c in X.columns:
        n = re.sub(r"[^0-9a-zA-Z_]+", "_", str(c))
        base, k = n, 1
        while n in seen:
            k += 1
            n = f"{base}_{k}"
        seen.add(n)
        new.append(n)
    X = X.copy()
    X.columns = new
    return X
