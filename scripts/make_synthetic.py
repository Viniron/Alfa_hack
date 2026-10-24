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

# ---------------------------------------------------------------- v10: задачи с ответами (мини-зоопарк)
ANS = ROOT / "_answers"
ANS.mkdir(parents=True, exist_ok=True)
import json  # noqa: E402


def save_answers(name: str, ids, y, metric: str, kind: str, **extra):
    pd.DataFrame({"id": ids, "y": y}).to_csv(ANS / f"{name}.csv", index=False)
    (ANS / f"{name}.json").write_text(json.dumps({"metric": metric, "kind": kind, **extra}, ensure_ascii=False), encoding="utf-8")


# 8. бинарная с метками fraud/legit (положительный класс — первый по алфавиту!), ROC-AUC, вероятность одной колонкой
n = 6000
df = base_features(n)
logit = 1.5 * df["x1"] + 0.6 * (df["cat_b"] == "C") - 0.2 * df["x2"] + rng.normal(scale=0.8, size=n)
df["status"] = np.where(logit > 1.0, "fraud", "legit")
tr, te = df.iloc[:4200].copy(), df.iloc[4200:].copy()
write_task("bin_fraud_legit", tr, te.drop(columns=["status"]), "status",
           "# Fraud detection\n\nPredict whether a transaction is fraudulent. Target column `status` takes values "
           "`fraud` and `legit`.\nFiles: `data/train.csv`, `data/test.csv`, `data/sample_submission.csv`.\n"
           "Evaluation metric: ROC-AUC. Submit the probability of the `fraud` class in column `status`.\n",
           sample=pd.DataFrame({"id": te["id"], "status": 0.0}))
save_answers("bin_fraud_legit", te["id"].values, te["status"].values, "roc_auc", "proba", positive="fraud")

# 9. мультикласс с форматом «колонка на класс» (вероятности), метрика logloss
n = 5000
df = base_features(n)
sc = np.c_[df["x1"], 0.5 * df["x3"] / 50 - 0.5, (df["cat_a"] == "red") * 1.0 - 0.3] + rng.normal(scale=0.5, size=(n, 3))
labels = np.array(["cat", "dog", "bird"])[sc.argmax(axis=1)]
df["animal"] = labels
tr, te = df.iloc[:3500].copy(), df.iloc[3500:].copy()
write_task("multi_proba_cols", tr, te.drop(columns=["animal"]), "animal",
           "# Классификация животных\n\nТри класса: cat, dog, bird. Таргет — колонка `animal`.\n"
           "Файлы: `data/train.csv`, `data/test.csv`, `data/sample_submission.csv`.\n"
           "Метрика — multiclass logloss. В ответе для каждого объекта — вероятности классов в колонках `cat`, `dog`, `bird`.\n",
           sample=pd.DataFrame({"id": te["id"], "cat": 1 / 3, "dog": 1 / 3, "bird": 1 / 3}))
save_answers("multi_proba_cols", te["id"].values, te["animal"].values, "logloss", "proba_columns", classes=["cat", "dog", "bird"])

# 10. текстовая классификация: тема определяется словами (TF-IDF должен решать), macro F1
n = 4000
topics = {
    "sport": ["матч", "гол", "команда", "тренер", "чемпионат", "игрок", "стадион", "победа"],
    "finance": ["банк", "кредит", "ставка", "акции", "биржа", "инвестор", "прибыль", "валюта"],
    "tech": ["процессор", "смартфон", "обновление", "приложение", "сервер", "код", "робот", "нейросеть"],
    "health": ["врач", "лечение", "вакцина", "больница", "пациент", "диагноз", "симптом", "здоровье"],
}
filler = ["сегодня", "вчера", "новый", "очень", "также", "который", "после", "между", "однако", "возможно"]
names = list(topics)
y_t = rng.choice(names, size=n)
texts = []
for t in y_t:
    words = list(rng.choice(topics[t], size=rng.integers(2, 5))) + list(rng.choice(filler, size=rng.integers(4, 10)))
    rng.shuffle(words)
    texts.append(" ".join(words))
df = pd.DataFrame({"id": np.arange(n), "text": texts, "length_hint": [len(t) for t in texts], "topic": y_t})
tr, te = df.iloc[:2800].copy(), df.iloc[2800:].copy()
write_task("text_clf", tr, te.drop(columns=["topic"]), "topic",
           "# Темы новостей\n\nОпределите тему короткого текста `text`: sport, finance, tech, health. Таргет `topic`.\n"
           "Файлы `train.csv`, `test.csv`, `sample_submission.csv` рядом с task.md. Метрика macro F1.\n",
           sample=pd.DataFrame({"id": te["id"], "topic": "sport"}), subdir=".")
save_answers("text_clf", te["id"].values, te["topic"].values, "macro_f1", "label")

# 11. классификация с 40% точных дубликатов строк (часть — с другими метками), macro F1
n_u = 3000
df = base_features(n_u)
sc = 1.2 * df["x1"] + 0.8 * (df["cat_b"] == "A") + rng.normal(scale=0.6, size=n_u)
df["kind"] = np.where(sc > 1.2, "high", np.where(sc < -0.6, "low", "mid"))
dup = df.sample(2000, replace=True, random_state=1).copy()
flip = rng.random(len(dup)) < 0.15
dup.loc[flip, "kind"] = rng.choice(["high", "mid", "low"], size=int(flip.sum()))
df = pd.concat([df, dup], ignore_index=True).sample(frac=1.0, random_state=2).reset_index(drop=True)
df["id"] = np.arange(len(df))
tr, te = df.iloc[:3600].copy(), df.iloc[3600:].copy()
write_task("dup_clf", tr, te.drop(columns=["kind"]), "kind",
           "# Сегмент клиента\n\nМногоклассовая классификация: `kind` (high / mid / low). Метрика macro F1.\n"
           "Файлы: `data/train.csv`, `data/test.csv`, `data/sample_submission.csv`.\n",
           sample=pd.DataFrame({"id": te["id"], "kind": "mid"}))
save_answers("dup_clf", te["id"].values, te["kind"].values, "macro_f1", "label")

# 12. регрессия с тяжёлыми хвостами шума и метрикой MAE (функция потерь должна стать L1)
n = 5000
df = base_features(n)
noise = rng.standard_t(df=1.5, size=n) * 2.0
df["duration"] = 10 + 4 * df["x1"] + 0.1 * df["x3"] + 3 * (df["cat_b"] == "E") + noise
tr, te = df.iloc[:3500].copy(), df.iloc[3500:].copy()
write_task("reg_mae_heavy", tr, te.drop(columns=["duration"]), "duration",
           "# Длительность\n\nРегрессия: предсказать `duration`. Основная метрика — MAE (mean absolute error).\n"
           "Файлы: `data/train.csv`, `data/test.csv`, `data/sample_submission.csv`.\n",
           sample=pd.DataFrame({"id": te["id"], "duration": 0.0}))
save_answers("reg_mae_heavy", te["id"].values, te["duration"].values, "mae", "value")
print("готово (12 задач + ответы)")
