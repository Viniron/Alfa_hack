"""Синтетическая «приватная» задача с датами и разбиением по времени: продажи магазинов по дням.
train = 2022-01-01..2023-12-31, test = 2024-01-01..2024-06-30 (те же магазины + новые). Метрика RMSE.
Запуск: python scripts/make_synthetic_time.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "data" / "private_like" / "reg_time_dates"
rng = np.random.default_rng(1)
n_stores = 120
stores = pd.DataFrame({"store_id": [f"S{i:03d}" for i in range(n_stores)],
                       "region": rng.choice(["north", "south", "west", "east"], n_stores),
                       "store_size": rng.integers(50, 500, n_stores),
                       "level": rng.normal(100, 30, n_stores)})
dates = pd.date_range("2022-01-01", "2024-06-30", freq="D")
rows = []
for _, st in stores.iterrows():
    sub = rng.choice(len(dates), size=int(len(dates) * 0.35), replace=False)
    for j in np.sort(sub):
        d = dates[j]
        season = 20 * np.sin(2 * np.pi * (d.dayofyear / 365.0))
        trend = 0.02 * (d - dates[0]).days
        promo = int(rng.random() < 0.2)
        weekend = int(d.dayofweek >= 5)
        y = st["level"] + season + trend + 15 * promo + 8 * weekend + 0.05 * st["store_size"] + rng.normal(0, 8)
        rows.append((st["store_id"], st["region"], st["store_size"], promo, d.strftime("%Y-%m-%d"), max(0.0, y)))
df = pd.DataFrame(rows, columns=["store_id", "region", "store_size", "promo", "date", "sales"])
# новые магазины только в тесте
new = []
for i in range(15):
    lvl = rng.normal(100, 30)
    size = rng.integers(50, 500)
    for j in rng.choice(np.flatnonzero(dates >= "2024-01-01"), size=60, replace=False):
        d = dates[j]
        season = 20 * np.sin(2 * np.pi * (d.dayofyear / 365.0))
        y = lvl + season + 0.02 * (d - dates[0]).days + 0.05 * size + rng.normal(0, 8)
        new.append((f"N{i:03d}", rng.choice(["north", "south", "west", "east"]), size, int(rng.random() < 0.2), d.strftime("%Y-%m-%d"), max(0.0, y)))
df = pd.concat([df, pd.DataFrame(new, columns=df.columns)], ignore_index=True)
df = df.sample(frac=1, random_state=0).reset_index(drop=True)
df.insert(0, "id", range(len(df)))
tr = df[df["date"] < "2024-01-01"].copy()
te = df[df["date"] >= "2024-01-01"].copy()
(ROOT / "data").mkdir(parents=True, exist_ok=True)
tr.to_csv(ROOT / "data" / "train.csv", index=False)
te.drop(columns=["sales"]).to_csv(ROOT / "data" / "test.csv", index=False)
pd.DataFrame({"id": te["id"], "sales": 0.0}).to_csv(ROOT / "data" / "sample_submission.csv", index=False)
(ROOT / "task.md").write_text("# Продажи магазинов\n\nРегрессия: предсказать дневные продажи `sales` магазина по признакам и дате `date`.\n"
                              "Данные: `data/train.csv`, `data/test.csv`, `data/sample_submission.csv`. Метрика RMSE.\n"
                              "Ответ: `submission.csv` с колонками `id,sales`.\n", encoding="utf-8")
print("train", tr.shape, "test", te.shape, "магазинов в тесте без истории:", te[~te.store_id.isin(tr.store_id)].store_id.nunique())
