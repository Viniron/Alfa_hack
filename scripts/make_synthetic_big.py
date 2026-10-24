"""Большая синтетическая задача для стресс-теста по памяти и времени (приватные задачи могут быть крупнее публичных).

big_bin: бинарная классификация, 400 000 строк train / 150 000 test, 40 числовых + 6 категориальных признаков
(в том числе высокой кардинальности), метрика ROC-AUC. Запуск: python scripts/make_synthetic_big.py [n_train]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "data" / "private_like"
rng = np.random.default_rng(1)
n_tr = int(sys.argv[1]) if len(sys.argv) > 1 else 400_000
n_te = int(n_tr * 0.375)
n = n_tr + n_te

num = {f"f{j}": rng.normal(size=n).astype("float32") for j in range(40)}
df = pd.DataFrame(num)
df.insert(0, "id", np.arange(n))
df["cat_city"] = rng.choice([f"city_{k}" for k in range(300)], size=n)
df["cat_dev"] = rng.choice(["ios", "android", "web", None], size=n, p=[0.3, 0.5, 0.15, 0.05])
df["cat_seg"] = rng.choice(list("ABCDEFGH"), size=n)
df["cat_code"] = rng.integers(0, 5000, size=n).astype(str)
df["cnt_1"] = rng.poisson(3, size=n).astype("float32")
df["cnt_2"] = rng.integers(0, 50, size=n).astype("float32")
for j in (3, 7, 11):
    df.loc[rng.random(n) < 0.1, f"f{j}"] = np.nan
logit = (1.5 * df["f0"].fillna(0) - 0.8 * df["f1"].fillna(0) + 0.6 * df["f2"].fillna(0) * df["f3"].fillna(0)
         + (df["cat_seg"].isin(["A", "B"])) * 0.7 + (df["cat_dev"] == "ios") * 0.4 + 0.05 * df["cnt_2"]
         + rng.normal(scale=1.0, size=n) - 1.0)
df["target"] = (logit > 0).astype(int)
tr, te = df.iloc[:n_tr].copy(), df.iloc[n_tr:].drop(columns=["target"]).copy()
d = ROOT / "big_bin"
(d / "data").mkdir(parents=True, exist_ok=True)
tr.to_csv(d / "data" / "train.csv", index=False)
te.to_csv(d / "data" / "test.csv", index=False)
pd.DataFrame({"id": te["id"], "target": 0}).to_csv(d / "data" / "sample_submission.csv", index=False)
(d / "task.md").write_text(
    "# Отклик на предложение\n\nБинарная классификация: предскажите `target` (0/1).\n"
    "Данные: `data/train.csv`, `data/test.csv`, `data/sample_submission.csv`.\nМетрика — ROC-AUC. Больше — лучше.\n"
    "Файл `submission.csv` с колонками `id,target` (вероятность класса 1).\n", encoding="utf-8")
print("создано:", d, tr.shape, te.shape, "доля 1:", round(tr["target"].mean(), 3))
