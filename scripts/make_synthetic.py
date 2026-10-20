"""Генерирует маленькие «похожие на приватные» задачи в data/private_like/ для стресс-тестов агента.

Случаи: бинарная классификация, регрессия без data_dictionary, строковые метки с пробелами,
пропуски в категориях, очень маленький train (500 строк), даты и текст, таргет в CSV без sample_submission.
Запуск: python scripts/make_synthetic.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "data" / "private_like"
rng = np.random.default_rng(0)


def write_task(name: str, train: pd.DataFrame, test: pd.DataFrame, target: str, task_md: str,
               sample: pd.DataFrame | None = None, dictionary: pd.DataFrame | None = None, subdir: str = "data"):
    d = ROOT / name
    (d / subdir).mkdir(parents=True, exist_ok=True)
    train.to_csv(d / subdir / "train.csv", index=False)
    test.to_csv(d / subdir / "test.csv", index=False)
    if sample is not None:
        sample.to_csv(d / subdir / "sample_submission.csv", index=False)
    if dictionary is not None:
        dictionary.to_csv(d / subdir / "data_dictionary.csv", index=False)
    (d / "task.md").write_text(task_md, encoding="utf-8")
    print("создано:", d)


def base_features(n: int) -> pd.DataFrame:
    return pd.DataFrame({
        "id": np.arange(n),
        "x1": rng.normal(size=n),
        "x2": rng.exponential(2.0, size=n),
        "x3": rng.integers(0, 100, size=n).astype(float),
        "cat_a": rng.choice(["red", "green", "blue", None], size=n, p=[0.4, 0.3, 0.2, 0.1]),
        "cat_b": rng.choice(["A", "B", "C", "D", "E"], size=n),
        "flag": rng.integers(0, 2, size=n),
    })


# 1. бинарная классификация, строковые метки с пробелами, пропуски в категориях, метрика ROC-AUC
n = 6000
df = base_features(n)
logit = 1.2 * df["x1"] - 0.3 * df["x2"] + (df["cat_a"] == "red") * 0.8 + df["flag"] * 0.5 + rng.normal(scale=0.7, size=n)
df["is_churn"] = np.where(logit > 0.3, "yes churn", "no churn")
tr, te = df.iloc[:4500].copy(), df.iloc[4500:].drop(columns=["is_churn"]).copy()
write_task("bin_churn", tr, te, "is_churn",
           "# Отток клиентов\n\nПостройте модель бинарной классификации: предскажите `is_churn` (yes churn / no churn).\n"
           "Данные: `data/train.csv`, `data/test.csv`, `data/sample_submission.csv`.\nМетрика — ROC-AUC. Больше — лучше.\n"
           "Файл `submission.csv` с колонками `id,is_churn` (строковая метка).\n",
           sample=pd.DataFrame({"id": te["id"], "is_churn": "no churn"}),
           dictionary=pd.DataFrame({"feature": list(tr.columns), "role": ["id"] + ["feature"] * 6 + ["target"],
                                    "dtype": ["numeric", "numeric", "numeric", "numeric", "category", "category", "binary", "category"]}))

# 2. регрессия без data_dictionary и без sample_submission, файлы в корне, таргет с отрицательными значениями
n = 3000
df = base_features(n)
df["price_delta"] = 3 * df["x1"] - 2 * np.log1p(df["x2"]) + 0.05 * df["x3"] + rng.normal(size=n) - 2
tr, te = df.iloc[:2200].copy(), df.iloc[2200:].drop(columns=["price_delta"]).copy()
write_task("reg_nodict", tr, te, "price_delta",
           "# Изменение цены\n\nНужно предсказать изменение цены `price_delta` (может быть отрицательным).\n"
           "Файлы train.csv и test.csv лежат рядом. Оценка: MAE.\nОтвет: submission.csv с колонками id и price_delta.\n",
           subdir=".")

# 3. очень маленький train (500 строк), мультикласс с редким классом, числовые метки классов
n = 700
df = base_features(n)
cls = np.where(df["x1"] > 1.0, 2, np.where(df["x2"] > 3, 1, 0))
cls[:6] = 3  # очень редкий класс
df["category_id"] = cls
tr, te = df.iloc[:500].copy(), df.iloc[500:].drop(columns=["category_id"]).copy()
write_task("tiny_multiclass", tr, te, "category_id",
           "# Маленькая задача\n\nМногоклассовая классификация, таргет `category_id` (целое число: 0,1,2,3).\n"
           "Пути: `inputs/train.csv`, `inputs/test.csv`, `inputs/sample_submission.csv`. Метрика: macro F1.\n",
           sample=pd.DataFrame({"id": te["id"], "category_id": 0}), subdir="inputs")

# 4. регрессия с датами и текстом, другой id-колонкой и RMSLE
n = 4000
df = base_features(n).rename(columns={"id": "row_key"})
df["event_date"] = pd.to_datetime("2023-01-01") + pd.to_timedelta(rng.integers(0, 365, size=n), unit="D")
words = ["доставка", "возврат", "скидка", "жалоба", "подарок", "быстро", "дорого", "спасибо"]
df["comment"] = [" ".join(rng.choice(words, size=rng.integers(3, 9))) for _ in range(n)]
df["amount"] = np.exp(0.5 * df["x1"] + 0.1 * df["event_date"].dt.month + (df["comment"].str.contains("дорого")) * 0.7 + rng.normal(scale=0.3, size=n)) * 100
tr, te = df.iloc[:3000].copy(), df.iloc[3000:].drop(columns=["amount"]).copy()
write_task("reg_dates_text", tr, te, "amount",
           "# Сумма заказа\n\nРегрессия: предсказать `amount` по признакам, дате `event_date` и комментарию.\n"
           "Данные в `csv/train.csv`, `csv/test.csv`, `csv/sample_submission.csv`. Метрика RMSLE (меньше — лучше).\n"
           "Ответ: `submission.csv`, колонки `row_key,amount`.\n",
           sample=pd.DataFrame({"row_key": te["row_key"], "amount": 0.0}), subdir="csv")

# 5. бинарная с числовым таргетом 0/1 и метрикой F1, много пропусков
n = 5000
df = base_features(n)
df.loc[rng.random(n) < 0.3, "x1"] = np.nan
df.loc[rng.random(n) < 0.5, "cat_b"] = None
df["label"] = ((df["x1"].fillna(0) + df["x3"] / 50 + rng.normal(scale=0.5, size=n)) > 1.5).astype(int)
tr, te = df.iloc[:3500].copy(), df.iloc[3500:].drop(columns=["label"]).copy()
write_task("bin_f1_missing", tr, te, "label",
           "# Обнаружение события\n\nБинарная классификация, таргет `label` ∈ {0,1}. Метрика F1 положительного класса.\n"
           "Файлы: `train.csv`, `test.csv`, `sample_submission.csv` (в корне).\n",
           sample=pd.DataFrame({"id": te["id"], "label": 0}), subdir=".")
print("готово")

# 6. бинарная с ROC-AUC, числовой sample_submission (ждут вероятности), даты с часовым поясом, метки классов "None"/"NA"
n = 4000
df = base_features(n)
df["ts"] = [f"2024-0{rng.integers(1, 9)}-{rng.integers(10, 28)}T{rng.integers(10, 23)}:00:00Z" for _ in range(n)]
score_ = 1.5 * df["x1"] + 0.4 * (df["cat_b"] == "A") + rng.normal(scale=0.8, size=n)
df["target"] = np.where(score_ > 0.5, 1, 0)
tr, te = df.iloc[:3000].copy(), df.iloc[3000:].drop(columns=["target"]).copy()
write_task("bin_auc_tz", tr, te, "target",
           "# Вероятность события\n\nБинарная классификация. Таргет `target` (0/1). Метрика ROC AUC.\n"
           "Файлы: `d/train.csv`, `d/test.csv`, `d/sample_submission.csv`. В ответе `id,target` — вероятность класса 1.\n",
           sample=pd.DataFrame({"id": te["id"], "target": 0.5}), subdir="d")

# 7. мультикласс, где одна из меток — строка "None" (pandas читает её как NaN), другая "NA"
n = 2500
df = base_features(n)
lab = np.where(df["x1"] > 0.8, "High", np.where(df["x1"] < -0.8, "None", "NA"))
df["level"] = lab
tr, te = df.iloc[:1800].copy(), df.iloc[1800:].drop(columns=["level"]).copy()
write_task("multi_none_label", tr, te, "level",
           "# Уровень\n\nМногоклассовая классификация, таргет `level` (High / NA / None). Метрика macro F1.\n"
           "Файлы `train.csv`, `test.csv`, `sample_submission.csv` рядом с task.md.\n",
           sample=pd.DataFrame({"id": te["id"], "level": "NA"}), subdir=".")
print("готово (7 задач)")
