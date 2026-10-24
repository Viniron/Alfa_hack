"""Структуры в данных, которые обычный табличный бустинг не видит:

1. «Временная» колонка: период наблюдения, причём тест лежит в более позднем периоде, чем train
   (например, Year_Factor: train 1–5, test 6). Тогда валидация должна быть «вперёд по времени».
2. «Сущность»: одна и та же единица (здание, клиент, магазин) встречается в нескольких строках/периодах.
   Ключ сущности ищется жадно по признакам; затем строятся признаки истории таргета по сущности
   (без утечки: только предыдущие периоды, либо out-of-fold при отсутствии времени).
3. «Контекстные» признаки: колонки, постоянные внутри (период × категория) — например, погода штата за год.
   Для нового периода они принимают невиданные значения, и модель на них переобучается.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from common import LOG


# ------------------------------------------------------------------ временная колонка
def detect_time_col(train: pd.DataFrame, test: pd.DataFrame, feature_cols: list[str]) -> str | None:
    best = None
    for c in feature_cols:
        s, t = train[c], test[c]
        if not (pd.api.types.is_numeric_dtype(s) and pd.api.types.is_numeric_dtype(t)):
            continue
        s, t = s.dropna(), t.dropna()
        if len(s) < 10 or len(t) < 10:
            continue
        nun = s.nunique()
        if nun < 2 or nun > 200:
            continue
        if not np.allclose(s.values, np.round(s.values)):
            continue
        tr_max, te_min = float(s.max()), float(t.min())
        if te_min > tr_max and t.nunique() <= 20:
            # тест строго позже train: самый сильный сигнал
            score = 2.0 + 1.0 / nun
        elif te_min >= tr_max and (t.values > tr_max).mean() > 0.5:
            score = 1.0
        else:
            continue
        # периоды должны быть «плотными»: в каждом много строк
        if s.value_counts().min() < max(20, 0.005 * len(s)):
            score -= 0.5
        if best is None or score > best[1]:
            best = (c, score)
    if best:
        LOG.info("временная колонка: %s (train %s..%s, test %s..%s)", best[0], train[best[0]].min(), train[best[0]].max(),
                 test[best[0]].min(), test[best[0]].max())
        return best[0]
    return None


def derive_period_from_dates(train: pd.DataFrame, test: pd.DataFrame, feature_cols: list[str],
                             n_bins_max: int = 12) -> tuple[str, np.ndarray, np.ndarray] | None:
    """Если целочисленной временной колонки нет: ищем колонку с датами, по которой весь тест строго позже train.
    Ось времени режется на равные отрезки (до n_bins_max в train, не меньше ~300 строк на отрезок); тест
    получает номера отрезков строго больше последнего train-отрезка. Возвращает (колонка, периоды train, периоды test)."""
    from preprocess import _try_datetime

    best = None
    for c in feature_cols:
        s = train[c]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            continue
        ds = _try_datetime(s)
        if ds is None:
            continue
        dt = _try_datetime(test[c])
        if dt is None:
            continue
        ok_tr, ok_te = ds.notna(), dt.notna()
        if ok_tr.sum() < 100 or ok_te.sum() < 10:
            continue
        tr_max, tr_min, te_min = ds[ok_tr].max(), ds[ok_tr].min(), dt[ok_te].min()
        if not (te_min > tr_max):
            continue  # тест перемешан с train по времени — валидация по времени не нужна
        span = (tr_max - tr_min).total_seconds()
        if span <= 0:
            continue
        n_bins = int(min(n_bins_max, max(3, ok_tr.sum() // 300)))
        step = span / n_bins
        # номер отрезка считаем от конца train: train → 0..n_bins-1, тест → n_bins и дальше
        def period(v: pd.Series) -> np.ndarray:
            sec = (v - tr_min).dt.total_seconds().values
            out = np.floor(sec / step)
            out = np.where(sec >= span, np.floor((sec - span) / step) + n_bins, out)
            out = np.clip(out, 0, None)
            return np.where(np.isnan(sec), np.nan, out)
        p_tr, p_te = period(ds), period(dt)
        p_tr = np.where(np.isnan(p_tr), np.nan, np.minimum(p_tr, n_bins - 1))
        counts = pd.Series(p_tr).value_counts()
        if counts.min() < 20 or len(counts) < 3:
            continue
        cand = (c, p_tr.astype(float), p_te.astype(float), float(ok_tr.mean()))
        if best is None or cand[3] > best[3]:
            best = cand
    if best is None:
        return None
    c, p_tr, p_te, _ = best
    LOG.info("временная колонка по датам: %s (train %s..%s → %d отрезков, тест строго позже: отрезки %s..%s)",
             c, str(train[c].dropna().min())[:19], str(train[c].dropna().max())[:19], int(np.nanmax(p_tr)) + 1,
             int(np.nanmin(p_te)), int(np.nanmax(p_te)))
    return c, p_tr, p_te


# ------------------------------------------------------------------ контекстные признаки
def context_columns(train: pd.DataFrame, test: pd.DataFrame, num_cols: list[str], time_col: str | None = None,
                    min_unseen: float = 0.5) -> list[str]:
    """Числовые признаки с небольшим числом значений, у которых большинство тестовых значений
    не встречалось в train (погода нового года, курс валюты и т.п.). Деревья на таких значениях
    ведут себя непредсказуемо — есть смысл проверить гипотезу «убрать их»."""
    out: list[str] = []
    n = len(train)
    for c in num_cols:
        if c == time_col:
            continue
        s = train[c].dropna()
        if s.nunique() < 2 or s.nunique() > max(300, 0.02 * n):
            continue
        t = test[c].dropna()
        if len(t) < 10:
            continue
        unseen = (~t.isin(set(s.unique()))).mean()
        if unseen >= min_unseen:
            out.append(c)
    if out:
        LOG.info("контекстные признаки (значения теста не встречались в train): %d шт., например %s", len(out), out[:6])
    return out


# ------------------------------------------------------------------ сущности
class EntityEncoder:
    """Ищет ключ сущности и строит признаки истории таргета по ней."""

    def __init__(self, train: pd.DataFrame, test: pd.DataFrame, feature_cols: list[str], y: np.ndarray,
                 task_type: str, time_col: str | None, n_classes: int, max_search_rows: int = 120_000,
                 groups: np.ndarray | None = None):
        self.train, self.test = train, test
        self.y = np.asarray(y)
        self.groups = groups  # группы дубликатов строк: внутренние фолды истории держат их вместе
        self.task_type, self.time_col, self.n_classes = task_type, time_col, n_classes
        self.is_reg = task_type == "regression"
        cands = []
        n = len(train)
        for c in feature_cols:
            if c == time_col:
                continue
            nun = train[c].nunique(dropna=True)
            if nun < 2 or nun > 0.95 * n:
                continue
            cands.append(c)
        self.cands = cands
        self.max_search_rows = max_search_rows
        self.key: list[str] | None = None
        self.test_coverage = 0.0

    # ---------------------------------------------------------- поиск ключа
    def _codes(self, cols: list[str]) -> np.ndarray:
        both = pd.concat([self.train[cols], self.test[cols]], ignore_index=True)
        return both.groupby(cols, dropna=False, sort=False).ngroup().values

    def _gain(self, gid: np.ndarray) -> tuple[float, float]:
        """Выигрыш LOO-предсказания по группе на train-строках с соседями; возвращает (gain, coverage)."""
        n = len(self.y)
        g = gid[:n]
        df = pd.DataFrame({"g": g, "y": self.y})
        if self.is_reg:
            cnt = df.groupby("g").y.transform("size").values
            sm = df.groupby("g").y.transform("sum").values
            m = cnt > 1
            if m.sum() < 0.02 * n:
                return 0.0, float(m.mean())
            loo = (sm[m] - self.y[m]) / (cnt[m] - 1)
            base = self.y.mean()
            gain = float(((self.y[m] - base) ** 2).sum() - ((self.y[m] - loo) ** 2).sum())
            return gain, float(m.mean())
        # классификация: сколько строк LOO-большинство группы угадывает лучше глобального большинства
        yi = self.y.astype(int)
        major = np.bincount(yi).argmax()
        cnt = df.groupby("g").y.transform("size").values
        m = cnt > 1
        if m.sum() < 0.02 * n:
            return 0.0, float(m.mean())
        ct = pd.crosstab(g, yi)
        ct_rows = ct.reindex(g).values  # (n, k)
        ct_rows[np.arange(n), yi] -= 1  # LOO
        loo_major = ct_rows.argmax(axis=1)
        gain = float(((loo_major == yi)[m]).sum() - ((yi == major)[m]).sum())
        return gain, float(m.mean())

    def search_key(self, max_cols: int = 8) -> list[str] | None:
        if not self.cands:
            return None
        n = len(self.train)
        if n > self.max_search_rows:
            # поиск на подвыборке, признаки потом считаются на всех данных
            idx = np.random.RandomState(0).choice(n, self.max_search_rows, replace=False)
            sub = EntityEncoder(self.train.iloc[idx].reset_index(drop=True), self.test.iloc[:1000], self.cands,
                                self.y[idx], self.task_type, self.time_col, self.n_classes)
            key = sub.search_key(max_cols)
        else:
            key: list[str] = []
            best_gain = 0.0
            remaining = list(self.cands)
            while remaining and len(key) < max_cols:
                step_best = None
                for c in remaining:
                    try:
                        gain, cov = self._gain(self._codes(key + [c]))
                    except Exception:  # noqa: BLE001
                        continue
                    if step_best is None or gain > step_best[1]:
                        step_best = (c, gain, cov)
                if step_best is None or step_best[1] <= best_gain * 1.01 + 1e-9:
                    break
                key.append(step_best[0])
                remaining.remove(step_best[0])
                best_gain = step_best[1]
            if not key or best_gain <= 0:
                key = None
        if key:
            gid = self._codes(key)
            tr_keys = set(gid[: len(self.train)])
            self.test_coverage = float(np.isin(gid[len(self.train):], list(tr_keys)).mean())
            _, tr_cov = self._gain(gid)
            LOG.info("ключ сущности: %s | train-строк с соседями %.1f%%, test-строк с известной сущностью %.1f%%",
                     key, 100 * tr_cov, 100 * self.test_coverage)
            if self.test_coverage < 0.03:
                LOG.info("сущности почти не пересекаются с тестом — признак бесполезен")
                key = None
        else:
            LOG.info("ключ сущности не найден")
        self.key = key
        return key

    # ---------------------------------------------------------- признаки
    def _stats_from(self, src_gid: np.ndarray, src_y: np.ndarray, dst_gid: np.ndarray, prefix: str) -> pd.DataFrame:
        """Статистики таргета источника по группам, перенесённые на строки-приёмники."""
        out: dict[str, np.ndarray] = {}
        if self.is_reg:
            df = pd.DataFrame({"g": src_gid, "y": src_y})
            agg = df.groupby("g").y.agg(["mean", "count", "std"])
            m = agg.reindex(dst_gid)
            out[f"{prefix}_mean"] = m["mean"].values
            out[f"{prefix}_cnt"] = m["count"].fillna(0).values
            out[f"{prefix}_std"] = m["std"].values
        else:
            k = self.n_classes
            ct = pd.crosstab(src_gid, src_y.astype(int)).reindex(columns=range(k), fill_value=0)
            cnt = ct.sum(axis=1)
            freq = ct.div(cnt.replace(0, np.nan), axis=0)
            f = freq.reindex(dst_gid)
            out[f"{prefix}_cnt"] = cnt.reindex(dst_gid).fillna(0).values
            for j in range(k):
                out[f"{prefix}_p{j}"] = f[j].values
        return pd.DataFrame(out).astype("float32")

    def _time_features(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """История по предыдущим периодам (без утечки) для train и полная история для test."""
        tcol = self.time_col
        gid = self._codes(self.key)
        n = len(self.train)
        g_tr, g_te = gid[:n], gid[n:]
        t_tr = self.train[tcol].values.astype(float)
        t_te = self.test[tcol].values.astype(float)
        if self.is_reg:
            df = pd.DataFrame({"g": g_tr, "t": t_tr, "y": self.y, "y2": self.y ** 2})
            agg = df.groupby(["g", "t"]).agg(s=("y", "sum"), c=("y", "size"), s2=("y2", "sum"), m=("y", "mean")).sort_index()
            cum = agg.groupby(level=0)[["s", "c", "s2"]].cumsum() - agg[["s", "c", "s2"]]
            prev_m = agg.groupby(level=0)["m"].shift(1)
            prev_t = pd.Series(agg.index.get_level_values(1), index=agg.index).groupby(level=0).shift(1)
            hist = pd.DataFrame({"cs": cum["s"], "cc": cum["c"], "cs2": cum["s2"], "pm": prev_m, "pt": prev_t})
            idx = pd.MultiIndex.from_arrays([g_tr, t_tr])
            h = hist.reindex(idx)
            cc = h["cc"].values
            mean = np.where(cc > 0, h["cs"].values / np.where(cc > 0, cc, 1), np.nan)
            var = np.where(cc > 1, h["cs2"].values / np.where(cc > 0, cc, 1) - mean ** 2, np.nan)
            tr_feat = pd.DataFrame({"ent_mean": mean, "ent_cnt": np.nan_to_num(cc), "ent_std": np.sqrt(np.clip(var, 0, None)),
                                    "ent_last": h["pm"].values, "ent_gap": t_tr - h["pt"].values}).astype("float32")
            # test: вся история train по ключу
            full = df.groupby("g").agg(s=("y", "sum"), c=("y", "size"), s2=("y2", "sum"))
            last = agg.reset_index().sort_values("t").groupby("g").tail(1).set_index("g")[["m", "t"]]
            f = full.reindex(g_te)
            l = last.reindex(g_te)
            cc = f["c"].fillna(0).values
            mean = np.where(cc > 0, f["s"].values / np.where(cc > 0, cc, 1), np.nan)
            var = np.where(cc > 1, f["s2"].values / np.where(cc > 0, cc, 1) - mean ** 2, np.nan)
            te_feat = pd.DataFrame({"ent_mean": mean, "ent_cnt": cc, "ent_std": np.sqrt(np.clip(var, 0, None)),
                                    "ent_last": l["m"].values, "ent_gap": t_te - l["t"].values}).astype("float32")
            return tr_feat, te_feat
        # классификация: частоты классов по предыдущим периодам
        k = self.n_classes
        yi = self.y.astype(int)
        df = pd.DataFrame({"g": g_tr, "t": t_tr})
        for j in range(k):
            df[f"c{j}"] = (yi == j).astype(np.int32)
        agg = df.groupby(["g", "t"]).sum().sort_index()
        cum = agg.groupby(level=0).cumsum() - agg
        idx = pd.MultiIndex.from_arrays([g_tr, t_tr])
        h = cum.reindex(idx).values
        cnt = h.sum(axis=1)
        tr_feat = pd.DataFrame({"ent_cnt": np.nan_to_num(cnt)}, dtype="float32")
        for j in range(k):
            tr_feat[f"ent_p{j}"] = np.where(cnt > 0, h[:, j] / np.where(cnt > 0, cnt, 1), np.nan).astype("float32")
        full = df.drop(columns="t").groupby("g").sum()
        f = full.reindex(g_te).values
        cnt = np.nan_to_num(f.sum(axis=1))
        te_feat = pd.DataFrame({"ent_cnt": cnt}, dtype="float32")
        for j in range(k):
            te_feat[f"ent_p{j}"] = np.where(cnt > 0, f[:, j] / np.where(cnt > 0, cnt, 1), np.nan).astype("float32")
        return tr_feat, te_feat

    # ---------------------------------------------------------- лаги признаков сущности (только при наличии времени)
    def choose_lag_cols(self, num_cols: list[str], max_cols: int = 5) -> list[str]:
        """Числовые признаки, которые меняются у одной сущности от периода к периоду (рейтинг, цена...)."""
        if self.key is None or self.time_col is None:
            return []
        gid = self._codes(self.key)[: len(self.train)]
        sizes = pd.Series(gid).map(pd.Series(gid).value_counts())
        multi = sizes.values > 1
        if multi.sum() < 100:
            return []
        scores = {}
        for c in num_cols:
            if c == self.time_col or c in self.key:
                continue
            s = self.train[c]
            if s.nunique(dropna=True) < 3:
                continue
            nun = s[multi].groupby(gid[multi]).nunique(dropna=True)
            frac = float((nun > 1).mean())
            if frac >= 0.3:
                scores[c] = frac
        cols = [c for c, _ in sorted(scores.items(), key=lambda kv: -kv[1])[:max_cols]]
        if cols:
            LOG.info("лаги по сущности для признаков: %s", cols)
        self.lag_cols = cols
        return cols

    def _lag_features(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        cols = getattr(self, "lag_cols", [])
        tcol = self.time_col
        gid = self._codes(self.key)
        n = len(self.train)
        g_tr, g_te = gid[:n], gid[n:]
        t_tr = self.train[tcol].values.astype(float)
        tr_out, te_out = {}, {}
        for c in cols:
            v = pd.to_numeric(self.train[c], errors="coerce").values.astype(float)
            df = pd.DataFrame({"g": g_tr, "t": t_tr, "v": v})
            agg = df.groupby(["g", "t"]).v.mean().sort_index()
            prev = agg.groupby(level=0).shift(1)
            idx = pd.MultiIndex.from_arrays([g_tr, t_tr])
            pv = prev.reindex(idx).values
            tr_out[f"lag_{c}"] = pv
            tr_out[f"dlag_{c}"] = v - pv
            last = agg.reset_index().sort_values("t").groupby("g").tail(1).set_index("g").v
            lv = last.reindex(g_te).values
            vt = pd.to_numeric(self.test[c], errors="coerce").values.astype(float)
            te_out[f"lag_{c}"] = lv
            te_out[f"dlag_{c}"] = vt - lv
        return pd.DataFrame(tr_out).astype("float32"), pd.DataFrame(te_out).astype("float32")

    def build(self, tr_idx: np.ndarray | None, va_idx: np.ndarray | None):
        """Возвращает (extra_train_part, extra_val_part, extra_test). При tr_idx=None — для всего train (refit)."""
        if self.key is None:
            return None, None, None
        n = len(self.train)
        if self.time_col is not None:
            if not hasattr(self, "_time_cache"):
                self._time_cache = self._time_features()
            tr_feat, te_feat = self._time_cache
            if getattr(self, "use_lags", False) and getattr(self, "lag_cols", None):
                if not hasattr(self, "_lag_cache"):
                    self._lag_cache = self._lag_features()
                ltr, lte = self._lag_cache
                tr_feat = pd.concat([tr_feat.reset_index(drop=True), ltr.reset_index(drop=True)], axis=1)
                te_feat = pd.concat([te_feat.reset_index(drop=True), lte.reset_index(drop=True)], axis=1)
            if tr_idx is None:
                return tr_feat.reset_index(drop=True), None, te_feat.reset_index(drop=True)
            return tr_feat.iloc[tr_idx].reset_index(drop=True), tr_feat.iloc[va_idx].reset_index(drop=True), te_feat.reset_index(drop=True)
        gid = self._codes(self.key)
        g_tr, g_te = gid[:n], gid[n:]
        if tr_idx is None:
            tr_idx = np.arange(n)
        # train-часть: внутренние фолды (строка не видит свой таргет)
        parts = []
        if self.groups is not None:
            from sklearn.model_selection import GroupKFold

            perm = np.random.RandomState(7).permutation(int(self.groups.max()) + 1)
            splits = GroupKFold(n_splits=5).split(tr_idx, groups=perm[self.groups[tr_idx]])
        else:
            splits = KFold(n_splits=5, shuffle=True, random_state=7).split(tr_idx)
        for a, b in splits:
            src, dst = tr_idx[a], tr_idx[b]
            f = self._stats_from(g_tr[src], self.y[src], g_tr[dst], "ent")
            f.index = dst
            parts.append(f)
        tr_feat = pd.concat(parts).sort_index().reset_index(drop=True)
        va_feat = None
        if va_idx is not None:
            va_feat = self._stats_from(g_tr[tr_idx], self.y[tr_idx], g_tr[va_idx], "ent").reset_index(drop=True)
        te_feat = self._stats_from(g_tr[tr_idx], self.y[tr_idx], g_te, "ent").reset_index(drop=True)
        return tr_feat, va_feat, te_feat
