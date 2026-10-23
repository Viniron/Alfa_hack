"""Ночные эксперименты по регрессии (задача 1) на честной валидации вперёд по времени с маской новых категорий.

Повторяет признаки агента (база + история сущности + без контекстных) и проверяет кандидатов в гипотезы:
расширенная история сущности, уровень по группам за прошлый период, нормировка контекстных признаков
внутри периода, отбор признаков, более глубокий XGBoost. Запуск: venv python scripts/exp_reg.py [--variants ...]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "solution"))

import lightgbm as lgb  # noqa: E402
import xgboost as xgb  # noqa: E402

from entity import EntityEncoder, context_columns  # noqa: E402
from preprocess import FeatureBuilder, _sanitize_name, sanitize_columns  # noqa: E402

DATA = ROOT / "data/task1_energy/regression/participants"
N_JOBS = 2
TARGET, IDC, TCOL = "site_eui", "id", "Year_Factor"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def rmse(y, p, m=None):
    if m is not None:
        y, p = y[m], p[m]
    return float(np.sqrt(np.mean((y - p) ** 2)))


TFS = {"none": (lambda v: v, lambda v: v), "sqrt": (lambda v: np.sqrt(np.clip(v, 0, None)), np.square),
       "cbrt": (lambda v: np.cbrt(np.clip(v, 0, None)), lambda v: np.power(np.clip(v, 0, None), 3)),
       "log1p": (lambda v: np.log1p(np.clip(v, 0, None)), lambda v: np.expm1(np.clip(v, -20, 50)))}


def fit_predict(model, Xtr, ytr, Xva, yva, Xte, sqrt=True, seed=42, tf=None, w=None):
    if tf is None:
        tf = "sqrt" if sqrt else "none"
    f, g = TFS[tf]
    if model in ("lgb", "lgbfast"):
        fast = model == "lgbfast"
        m = lgb.LGBMRegressor(n_estimators=600 if fast else 4000, learning_rate=0.1 if fast else 0.03, num_leaves=63,
                              min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                              n_jobs=N_JOBS, random_state=seed, verbose=-1)
        m.fit(Xtr, f(ytr), sample_weight=w, eval_set=[(Xva, f(yva))], callbacks=[lgb.early_stopping(50 if fast else 150, verbose=False)])
        return g(m.predict(Xva)), g(m.predict(Xte)), int(m.best_iteration_), pd.Series(m.booster_.feature_importance("gain"), index=Xtr.columns)
    depth = 7 if model == "xgb" else 9
    m = xgb.XGBRegressor(n_estimators=4000, learning_rate=0.05, max_depth=depth, subsample=0.8, colsample_bytree=0.8,
                         min_child_weight=1 if model == "xgb" else 5, reg_lambda=1.0, tree_method="hist", enable_categorical=True,
                         max_cat_to_onehot=4, n_jobs=N_JOBS, random_state=seed, early_stopping_rounds=100, verbosity=0)
    m.fit(Xtr, f(ytr), sample_weight=w, eval_set=[(Xva, f(yva))], verbose=False)
    return g(m.predict(Xva)), g(m.predict(Xte)), int(m.best_iteration), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="v0,v1,v2,v3,v4,v5,v6")
    ap.add_argument("--models", default="lgb,xgb")
    ap.add_argument("--seeds", default="42,7,2024")
    ap.add_argument("--no-lags", action="store_true")
    ap.add_argument("--out", default="C:/Users/Vaint/alfa_runs/exp_reg")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    feature_cols = [c for c in train.columns if c not in (TARGET, IDC)]
    y = train[TARGET].astype(float).values
    t = train[TCOL].values.astype(int)
    fb = FeatureBuilder(train, test, feature_cols, [], target=train[TARGET])
    both = pd.concat([train[feature_cols], test[feature_cols]], ignore_index=True)
    XX = sanitize_columns(fb.build(both, "base"))
    n = len(train)
    X, Xt = XX.iloc[:n].reset_index(drop=True), XX.iloc[n:].reset_index(drop=True)
    # контекстные признаки (как в агенте) + коррелирующие
    ctx = context_columns(train, test, fb.types.numeric, TCOL)
    num = [c for c in fb.types.numeric if c != TCOL]
    corr = train[num].corr().abs()
    ctx_all = sorted(set(ctx) | {c for c in num if c not in ctx and corr.loc[c, ctx].max() >= 0.8})
    ctx_all_s = [_sanitize_name(c) for c in ctx_all]
    log(f"контекстных: {len(ctx)}, с коррелирующими: {len(ctx_all)}")
    # сущность (как в агенте): история по прошлым периодам
    ent = EntityEncoder(train, test, feature_cols, y, "regression", TCOL, 1)
    key = ent.search_key()
    log("ключ:", key)
    if not args.no_lags:
        ent.choose_lag_cols([c for c in fb.types.numeric if c not in set(ctx_all)])
    ent.use_lags = not args.no_lags
    e_tr, _, e_te = ent.build(None, None)
    gid = ent._codes(key)
    g_tr, g_te = gid[:n], gid[n:]

    # --- расширенная история: значение 2 периода назад, тренд, мин/макс, число периодов
    def ext_history():
        df = pd.DataFrame({"g": g_tr, "t": t, "y": y})
        agg = df.groupby(["g", "t"]).y.mean().sort_index()
        prev1 = agg.groupby(level=0).shift(1)
        prev2 = agg.groupby(level=0).shift(2)
        cummax = agg.groupby(level=0).cummax().groupby(level=0).shift(1)
        cummin = agg.groupby(level=0).cummin().groupby(level=0).shift(1)
        idx = pd.MultiIndex.from_arrays([g_tr, t])
        tr = pd.DataFrame({"ent_last2": prev2.reindex(idx).values, "ent_max": cummax.reindex(idx).values,
                           "ent_min": cummin.reindex(idx).values})
        tr["ent_trend"] = prev1.reindex(idx).values - tr["ent_last2"].values
        last = agg.reset_index().sort_values("t").groupby("g")
        l1 = last.nth(-1).set_index("g").y if hasattr(last.nth(-1), "set_index") else None
        tail2 = agg.reset_index().sort_values("t").groupby("g").tail(2)
        l2 = tail2.groupby("g").y.first()  # предпоследнее (если есть 2)
        cnt2 = tail2.groupby("g").size()
        l2 = l2.where(cnt2 >= 2)
        lmax = agg.groupby(level=0).max()
        lmin = agg.groupby(level=0).min()
        llast = agg.reset_index().sort_values("t").groupby("g").y.last()
        te = pd.DataFrame({"ent_last2": l2.reindex(g_te).values, "ent_max": lmax.reindex(g_te).values,
                           "ent_min": lmin.reindex(g_te).values})
        te["ent_trend"] = llast.reindex(g_te).values - te["ent_last2"].values
        return tr.astype("float32"), te.astype("float32")

    # --- уровень по группам за прошлый период (штат×тип здания, тип здания, штат×класс)
    def group_level():
        groups = [["State_Factor", "facility_type"], ["facility_type"], ["State_Factor", "building_class"]]
        tr_out, te_out = {}, {}
        tmax = int(t.max())
        for cols in groups:
            name = "lvl_" + "_".join(c[:5] for c in cols)
            df = train[cols + [TCOL]].copy()
            df["y"] = y
            agg = df.groupby(cols + [TCOL]).y.agg(["mean", "size"]).reset_index()
            # для строки периода T берём значение периода T-1 (последний доступный до T)
            vals = np.full(n, np.nan)
            for T in np.unique(t):
                prev = agg[agg[TCOL] < T].sort_values(TCOL).groupby(cols).tail(1)
                m = train[TCOL].values == T
                sub = train.loc[m, cols].merge(prev[cols + ["mean"]], on=cols, how="left")
                vals[m] = sub["mean"].values
            tr_out[name] = vals
            prev = agg.sort_values(TCOL).groupby(cols).tail(1)
            sub = test[cols].merge(prev[cols + ["mean"]], on=cols, how="left")
            te_out[name] = sub["mean"].values
        return pd.DataFrame(tr_out).astype("float32"), pd.DataFrame(te_out).astype("float32")

    # --- нормировка контекстных признаков внутри периода (z-score по периоду)
    def ctx_norm():
        tr_out, te_out = {}, {}
        for c in ctx:
            v_tr = pd.to_numeric(train[c], errors="coerce")
            v_te = pd.to_numeric(test[c], errors="coerce")
            z_tr = np.full(n, np.nan)
            for T in np.unique(t):
                m = t == T
                mu, sd = v_tr[m].mean(), v_tr[m].std()
                z_tr[m] = (v_tr[m] - mu) / (sd if sd and sd > 0 else 1.0)
            mu, sd = v_te.mean(), v_te.std()
            tr_out["zctx_" + _sanitize_name(c)] = z_tr
            te_out["zctx_" + _sanitize_name(c)] = ((v_te - mu) / (sd if sd and sd > 0 else 1.0)).values
        return pd.DataFrame(tr_out).astype("float32"), pd.DataFrame(te_out).astype("float32")

    def ctx_rank():
        tr_out, te_out = {}, {}
        for c in ctx:
            v_tr = pd.to_numeric(train[c], errors="coerce")
            v_te = pd.to_numeric(test[c], errors="coerce")
            r_tr = np.full(n, np.nan)
            for T in np.unique(t):
                m = t == T
                r_tr[m] = v_tr[m].rank(pct=True).values
            tr_out["rctx_" + _sanitize_name(c)] = r_tr
            te_out["rctx_" + _sanitize_name(c)] = v_te.rank(pct=True).values
        return pd.DataFrame(tr_out).astype("float32"), pd.DataFrame(te_out).astype("float32")

    rk_tr, rk_te = ctx_rank()

    def zctx_lags():
        """z-контекст прошлого периода той же сущности и его изменение (на всём z-контексте, до 8 колонок)."""
        ztr, zte = ctx_norm()
        cols = list(ztr.columns)[:8]
        df = pd.DataFrame({"g": g_tr, "t": t})
        tr_out, te_out = {}, {}
        for c in cols:
            df["v"] = ztr[c].values
            agg = df.groupby(["g", "t"]).v.mean().sort_index()
            prev = agg.groupby(level=0).shift(1)
            idx = pd.MultiIndex.from_arrays([g_tr, t])
            pv = prev.reindex(idx).values
            tr_out["dz_" + c] = ztr[c].values - pv
            last = agg.reset_index().sort_values("t").groupby("g").v.last()
            te_out["dz_" + c] = zte[c].values - last.reindex(g_te).values
        return pd.DataFrame(tr_out).astype("float32"), pd.DataFrame(te_out).astype("float32")

    zl_tr, zl_te = zctx_lags()
    ext_tr, ext_te = ext_history()
    lvl_tr, lvl_te = group_level()
    zc_tr, zc_te = ctx_norm()

    # маска новых категорий для валидации
    cats = [c for c in fb.types.categorical if train[c].nunique() <= 100]
    folds = []
    for T in (4, 5):
        tr_idx = np.flatnonzero(t < T)
        va_idx = np.flatnonzero(t == T)
        keep = np.ones(len(va_idx), bool)
        for c in cats:
            seen = set(train[c].iloc[tr_idx].dropna().unique())
            v = train[c].iloc[va_idx]
            keep &= ~(v.notna().values & ~v.isin(seen).values)
        folds.append((tr_idx, va_idx, keep))
        log(f"фолд год {T}: train {len(tr_idx)}, val {len(va_idx)}, в маске {keep.sum()}")

    base_cols = [c for c in X.columns if c not in ctx_all_s]
    variants = {
        "v0": dict(desc="база агента: base − контекст + история сущности + лаги, sqrt", extra=[]),
        "v1": dict(desc="+ расширенная история (last2, тренд, мин/макс)", extra=["ext"]),
        "v2": dict(desc="+ уровень по группам за прошлый период", extra=["lvl"]),
        "v3": dict(desc="+ история + уровень по группам", extra=["ext", "lvl"]),
        "v4": dict(desc="+ контекст, нормированный внутри периода", extra=["zctx"]),
        "v5": dict(desc="всё вместе", extra=["ext", "lvl", "zctx"]),
        "v6": dict(desc="база без sqrt", extra=[], sqrt=False),
        "v7": dict(desc="z-контекст + сырой контекст (не удалять)", extra=["zctx"], keep_ctx=True),
        "v8": dict(desc="ранги контекста внутри периода", extra=["rctx"]),
        "v9": dict(desc="z-контекст + ранги", extra=["zctx", "rctx"]),
        "v10": dict(desc="v7 + cbrt-таргет", extra=["zctx"], keep_ctx=True, tf="cbrt"),
        "v11": dict(desc="v7 + log1p-таргет", extra=["zctx"], keep_ctx=True, tf="log1p"),
        "v12": dict(desc="v7 + лаги z-контекста по сущности (изменение относительного климата)", extra=["zctx", "zlag"], keep_ctx=True),
        "v13": dict(desc="v7 без sqrt", extra=["zctx"], keep_ctx=True, tf="none"),
        "v14": dict(desc="база + веса свежести 0.5", extra=[], recency=0.5),
        "v15": dict(desc="база + веса свежести 1.0", extra=[], recency=1.0),
        "v16": dict(desc="база + веса свежести 2.0", extra=[], recency=2.0),
        "v17": dict(desc="z-контекст + свежесть 2.0", extra=["zctx"], recency=2.0),
        "v18": dict(desc="уровень по группам + свежесть 2.0", extra=["lvl"], recency=2.0),
        "v19": dict(desc="z-контекст + лаги z + свежесть 2.0", extra=["zctx", "zlag"], recency=2.0),
        "v20": dict(desc="свежесть 3.0", extra=[], recency=3.0),
    }
    extras = {"ext": (ext_tr, ext_te), "lvl": (lvl_tr, lvl_te), "zctx": (zc_tr, zc_te), "rctx": (rk_tr, rk_te), "zlag": (zl_tr, zl_te)}
    results = []
    for v in args.variants.split(","):
        cfg = variants[v]
        bc = list(X.columns) if cfg.get("keep_ctx") else base_cols
        parts_tr = [X[bc], e_tr] + [extras[e][0] for e in cfg["extra"]]
        parts_te = [Xt[bc], e_te] + [extras[e][1] for e in cfg["extra"]]
        Xv = pd.concat([p.reset_index(drop=True) for p in parts_tr], axis=1)
        Xtv = pd.concat([p.reset_index(drop=True) for p in parts_te], axis=1)
        seeds = [int(x) for x in args.seeds.split(",")]
        t0 = time.time()
        per_model = {m: [] for m in args.models.split(",")}
        blend_scores = []
        seg_rows = []
        for tr_idx, va_idx, keep in folds:
            preds = {}
            va_m = va_idx[keep]  # ранняя остановка и оценка — только по строкам в маске (как в агенте)
            w_tr = None
            if cfg.get("recency"):
                tt = t[tr_idx].astype(float)
                w_tr = 1.0 + cfg["recency"] * (tt - tt.min()) / max(1.0, tt.max() - tt.min())
            for model in per_model:
                ps = []
                for sd in seeds:
                    pva, _, it, _ = fit_predict(model, Xv.iloc[tr_idx], y[tr_idx], Xv.iloc[va_m], y[va_m], Xv.iloc[va_idx],
                                                sqrt=cfg.get("sqrt", True), seed=sd, tf=cfg.get("tf"), w=w_tr)
                    ps.append(pva)
                # pva — предсказание на строках маски, второй выход (тест-аргумент) — на всех строках валидации
                preds[model] = np.mean(ps, axis=0)
                per_model[model].append((rmse(y[va_m], preds[model]), float("nan")))
            blend = np.mean(list(preds.values()), axis=0)
            blend_scores.append((rmse(y[va_m], blend), float("nan")))
            # модель только по атрибутам (без истории сущности) для строк без истории
            ent_cols = [c for c in Xv.columns if c.startswith("ent_") or c.startswith("lag_") or c.startswith("dlag_")]
            Xa = Xv.drop(columns=ent_cols)
            pa, _, _, _ = fit_predict("lgb", Xa.iloc[tr_idx], y[tr_idx], Xa.iloc[va_m], y[va_m], Xa.iloc[va_idx[:5]],
                                      sqrt=cfg.get("sqrt", True), seed=42, tf=cfg.get("tf"), w=w_tr)
            nohist = e_tr["ent_cnt"].values[va_m] <= 0
            mixed = blend.copy()
            mixed[nohist] = pa[nohist]
            mixed2 = blend.copy()
            mixed2[nohist] = 0.5 * (pa[nohist] + blend[nohist])
            log(f"  строки без истории: бленд {rmse(y[va_m][nohist], blend[nohist]):.2f}, модель по атрибутам {rmse(y[va_m][nohist], pa[nohist]):.2f}, "
                f"среднее {rmse(y[va_m][nohist], 0.5 * (pa[nohist] + blend[nohist])):.2f} | всего: бленд {rmse(y[va_m], blend):.3f}, замена {rmse(y[va_m], mixed):.3f}, полусмесь {rmse(y[va_m], mixed2):.3f}")
            # линейная калибровка по OOF (в пределах фолда, 2 параметра)
            A = np.vstack([np.ones_like(blend), blend]).T
            coef = np.linalg.lstsq(A, y[va_m], rcond=None)[0]
            log(f"  калибровка a+b*pred: a={coef[0]:.2f} b={coef[1]:.3f} -> RMSE {rmse(y[va_m], A @ coef):.3f} (было {rmse(y[va_m], blend):.3f})")
            # разбор остатков бленда по сегментам
            err = (y[va_m] - blend) ** 2
            seg = pd.DataFrame({"err": err, "hist": e_tr["ent_cnt"].values[va_m] > 0,
                                "ftype": train["facility_type"].values[va_m], "state": train["State_Factor"].values[va_m],
                                "y": y[va_m]})
            seg_rows.append(seg)
        seg = pd.concat(seg_rows)
        log("  RMSE по истории сущности: " + json.dumps({str(k): [round(float(np.sqrt(v.err.mean())), 2), len(v)] for k, v in seg.groupby("hist")}))
        log("  доля суммы ошибок по y: " + json.dumps({str(k): round(float(v.err.sum() / seg.err.sum()), 3) for k, v in seg.groupby(pd.cut(seg.y, [0, 50, 100, 200, 400, 2000]))}))
        top = seg.groupby("ftype").err.agg(["sum", "size"]).sort_values("sum", ascending=False).head(6)
        log("  типы зданий с наибольшей суммой ошибок: " + json.dumps({k: [round(float(v["sum"] / seg.err.sum()), 3), int(v["size"])] for k, v in top.iterrows()}))
        r = {"variant": v, "desc": cfg["desc"], "n_features": Xv.shape[1], "sec": round(time.time() - t0),
             "blend_masked": round(float(np.mean([b[0] for b in blend_scores])), 3),
             "blend_folds": [round(b[0], 3) for b in blend_scores], "blend_full": [round(b[1], 3) for b in blend_scores]}
        for model, sc in per_model.items():
            r[f"{model}_masked"] = round(float(np.mean([a for a, _ in sc])), 3)
            r[f"{model}_folds"] = [round(a, 3) for a, _ in sc]
        results.append(r)
        log(json.dumps(r, ensure_ascii=False))
        (out_dir / "results_seeds.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    log("готово")


if __name__ == "__main__":
    main()
