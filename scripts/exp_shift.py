"""Локальный эксперимент по сдвигу train/test в задаче 2 (классификация).

Проверяет универсальные приёмы устойчивости к сдвигу без знания меток теста:
 - удаление признаков, сильнее всего отличающих тест от train (adversarial feature pruning);
 - обучение с весами «похожести на тест» (importance weighting);
 - без весов классов / с sqrt-весами;
и смотрит, как меняются CV (обычная, взвешенная, на «похожих на тест» строках) и распределение
предсказанных классов на тесте. Запуск: venv python scripts/exp_shift.py [--variants v0,v1,...] [--out dir]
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
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from preprocess import FeatureBuilder, sanitize_columns  # noqa: E402

DATA = ROOT / "data/task2_cyber/multiclass/participants"
N_JOBS = 4


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def adversarial(X: pd.DataFrame, Xt: pd.DataFrame, seed: int = 0):
    XX = pd.concat([X, Xt], ignore_index=True)
    yy = np.r_[np.zeros(len(X)), np.ones(len(Xt))]
    p = np.zeros(len(XX))
    imp = None
    for a, b in StratifiedKFold(3, shuffle=True, random_state=seed).split(XX, yy):
        clf = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.08, num_leaves=31, subsample=0.8, subsample_freq=1,
                                 colsample_bytree=0.8, verbose=-1, n_jobs=N_JOBS, random_state=seed)
        clf.fit(XX.iloc[a], yy[a])
        p[b] = clf.predict_proba(XX.iloc[b])[:, 1]
        g = pd.Series(clf.booster_.feature_importance("gain"), index=XX.columns)
        imp = g if imp is None else imp + g
    auc = roc_auc_score(yy, p)
    return p[: len(X)], p[len(X):], float(auc), imp.sort_values(ascending=False)


def macro_f1(y, pred, w=None):
    return float(f1_score(y, pred, average="macro", sample_weight=w))


def tune_mult(y, proba, w=None, lo=1 / 3, hi=3.0, rounds=2):
    k = proba.shape[1]
    m = np.ones(k)
    best = macro_f1(y, proba.argmax(1), w)
    grid = [0.5, 0.7, 0.85, 1.2, 1.5, 2.0]
    for _ in range(rounds):
        improved = False
        for j in range(k):
            cur, best_v = m[j], m[j]
            for g in grid:
                m[j] = float(np.clip(cur * g, lo, hi))
                s = macro_f1(y, (proba * m).argmax(1), w)
                if s > best + 1e-6:
                    best, best_v, improved = s, m[j], True
            m[j] = best_v
        if not improved:
            break
    return m, best


def cv_eval(X, Xt, y, n_classes, cw="sqrt", sample_w=None, params=None, n_folds=5, seed=42):
    params = params or {}
    oof = np.zeros((len(X), n_classes))
    tp = np.zeros((len(Xt), n_classes))
    counts = np.bincount(y, minlength=n_classes).astype(float)
    cw_vec = None
    if cw == "sqrt":
        cw_vec = np.sqrt(len(y) / (n_classes * counts))
    elif cw == "balanced":
        cw_vec = len(y) / (n_classes * counts)
    iters = []
    for tr, va in StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(X, y):
        w = np.ones(len(tr))
        if cw_vec is not None:
            w = w * cw_vec[y[tr]]
        if sample_w is not None:
            w = w * sample_w[tr]
        model = lgb.LGBMClassifier(objective="multiclass", num_class=n_classes,
                                   n_estimators=params.get("n_estimators", 600), learning_rate=params.get("learning_rate", 0.1),
                                   num_leaves=params.get("num_leaves", 63), min_child_samples=20, subsample=0.8, subsample_freq=1,
                                   colsample_bytree=0.8, reg_lambda=1.0, max_bin=255, n_jobs=N_JOBS, random_state=seed, verbose=-1,
                                   cat_smooth=10, max_cat_to_onehot=4)
        model.fit(X.iloc[tr], y[tr], sample_weight=w, eval_set=[(X.iloc[va], y[va])],
                  callbacks=[lgb.early_stopping(params.get("es", 50), verbose=False)])
        oof[va] = model.predict_proba(X.iloc[va])
        tp += model.predict_proba(Xt) / n_folds
        iters.append(int(model.best_iteration_ or model.n_estimators_))
    return oof, tp, iters


def report(name, oof, tp, y, classes, p_tr, w03, w10, top20):
    k = len(classes)
    pred = oof.argmax(1)
    out = {"name": name}
    out["f1_plain"] = macro_f1(y, pred)
    out["f1_w03"] = macro_f1(y, pred, w03)
    out["f1_w10"] = macro_f1(y, pred, w10)
    out["f1_top20"] = macro_f1(y[top20], pred[top20])
    m, s = tune_mult(y, oof, w03)
    out["f1_w03_tuned"] = s
    out["mult"] = np.round(m, 2).tolist()
    per = f1_score(y, pred, average=None, labels=list(range(k)))
    out["per_class_f1"] = {c: round(float(v), 3) for c, v in zip(classes, per)}
    per20 = f1_score(y[top20], pred[top20], average=None, labels=list(range(k)))
    out["per_class_f1_top20"] = {c: round(float(v), 3) for c, v in zip(classes, per20)}
    share = np.bincount(tp.argmax(1), minlength=k) / len(tp) * 100
    out["test_share"] = {c: round(float(v), 2) for c, v in zip(classes, share)}
    share_m = np.bincount((tp * m).argmax(1), minlength=k) / len(tp) * 100
    out["test_share_tuned"] = {c: round(float(v), 2) for c, v in zip(classes, share_m)}
    # средняя уверенность на тесте и в OOF — косвенный индикатор «чужих» строк
    out["conf_test"] = round(float(tp.max(1).mean()), 3)
    out["conf_oof"] = round(float(oof.max(1).mean()), 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="v0,v1,v2,v3,v4,v5,v6,v7")
    ap.add_argument("--out", default="C:/Users/Vaint/alfa_runs/exp_shift")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    target, idc = "attack_cat", "id"
    feature_cols = [c for c in train.columns if c not in (target, idc)]
    classes = sorted(train[target].unique().tolist())
    y = train[target].map({c: i for i, c in enumerate(classes)}).values
    k = len(classes)
    fb = FeatureBuilder(train, test, feature_cols, [])
    both = pd.concat([train[feature_cols], test[feature_cols]], ignore_index=True)
    XX = sanitize_columns(fb.build(both, "base"))
    X, Xt = XX.iloc[: len(train)].reset_index(drop=True), XX.iloc[len(train):].reset_index(drop=True)
    log("признаки:", X.shape, "классы:", classes)

    # --- adversarial validation на полном наборе признаков
    p_tr, p_te, auc, imp = adversarial(X, Xt)
    log(f"adversarial AUC={auc:.3f}; топ сдвига: {imp.head(12).round(0).to_dict()}")
    # веса строк
    pc = np.clip(p_tr, 1e-3, 1 - 1e-3)
    raw = pc / (1 - pc)
    raw = raw / np.median(raw)
    w03 = np.clip(raw, 0.3, 3.0)
    w10 = np.clip(raw, 0.1, 10.0)
    top20 = p_tr >= np.quantile(p_tr, 0.8)
    # распределение классов среди «похожих на тест» строк train
    dist = {}
    for nm, msk in [("all", np.ones(len(y), bool)), ("top10", p_tr >= np.quantile(p_tr, 0.9)), ("top20", top20),
                    ("bottom50", p_tr <= np.quantile(p_tr, 0.5))]:
        cnt = np.bincount(y[msk], minlength=k) / msk.sum() * 100
        dist[nm] = {c: round(float(v), 2) for c, v in zip(classes, cnt)}
    log("доли классов по похожести на тест:", json.dumps(dist, ensure_ascii=False))
    # p(test) по классам train
    log("средний p(test) по классам:", {c: round(float(p_tr[y == i].mean()), 3) for i, c in enumerate(classes)})

    # --- итеративное удаление признаков сдвига
    drop_iter = []
    auc_path = [auc]
    Xc, Xtc = X, Xt
    imp_c = imp
    for step in range(10):
        f = imp_c.index[0]
        drop_iter.append(f)
        Xc, Xtc = Xc.drop(columns=[f]), Xtc.drop(columns=[f])
        _, _, a2, imp_c = adversarial(Xc, Xtc)
        auc_path.append(a2)
        log(f"  удалён {f}: AUC={a2:.3f}")
        if a2 < 0.7:
            break
    log("путь удаления:", drop_iter, [round(a, 3) for a in auc_path])
    ct_cols = [c for c in X.columns if c.startswith("ct_")]

    variants = {
        "v0": dict(desc="база: sqrt-веса классов", drop=[], cw="sqrt", sw=None),
        "v1": dict(desc="без весов классов", drop=[], cw=None, sw=None),
        "v2": dict(desc="минус топ-3 признака сдвига", drop=drop_iter[:3], cw="sqrt", sw=None),
        "v3": dict(desc="минус топ-5 признаков сдвига", drop=drop_iter[:5], cw="sqrt", sw=None),
        "v4": dict(desc=f"минус признаки сдвига до AUC<0.7 ({len(drop_iter)})", drop=drop_iter, cw="sqrt", sw=None),
        "v5": dict(desc="веса похожести на тест в обучении [0.2,5]", drop=[], cw="sqrt", sw=np.clip(raw, 0.2, 5.0)),
        "v6": dict(desc="v4 + веса похожести", drop=drop_iter, cw="sqrt", sw=np.clip(raw, 0.2, 5.0)),
        "v7": dict(desc="минус все ct_* (ручной ориентир)", drop=ct_cols, cw="sqrt", sw=None),
        "v8": dict(desc="минус все ct_*, без весов классов", drop=ct_cols, cw=None, sw=None),
        "v9": dict(desc="минус топ-5 сдвига, без весов классов", drop=drop_iter[:5], cw=None, sw=None),
    }
    results = []
    for v in args.variants.split(","):
        cfg = variants[v]
        t0 = time.time()
        Xv, Xtv = X.drop(columns=cfg["drop"]), Xt.drop(columns=cfg["drop"])
        oof, tp, iters = cv_eval(Xv, Xtv, y, k, cw=cfg["cw"], sample_w=cfg["sw"], n_folds=args.folds)
        r = report(v, oof, tp, y, classes, p_tr, w03, w10, top20)
        r["desc"], r["drop"], r["iters"], r["sec"] = cfg["desc"], cfg["drop"], iters, round(time.time() - t0)
        if cfg["drop"]:
            _, _, a3, _ = adversarial(Xv, Xtv)
            r["auc_after"] = round(a3, 3)
        results.append(r)
        log(json.dumps(r, ensure_ascii=False))
        np.save(out_dir / f"{v}_oof.npy", oof)
        np.save(out_dir / f"{v}_test.npy", tp)
        (out_dir / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    np.save(out_dir / "p_train.npy", p_tr)
    np.save(out_dir / "p_test.npy", p_te)
    log("готово")


if __name__ == "__main__":
    main()
