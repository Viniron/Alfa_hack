"""Стресс-тесты: прогоняет агента на всех задачах из data/private_like/ и печатает сводку.

Запуск: python scripts/run_synthetic.py [--budget 120] [--llm off|mock] [--only name]
Каждая задача копируется в C:/Users/Vaint/alfa_runs/syn_<name>/ (или $ALFA_RUNS), запускается
`python solution.py task.md`, затем check_submission.py. Итог — таблица статусов.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path(os.getenv("ALFA_RUNS", "C:/Users/Vaint/alfa_runs"))
PY = sys.executable


def score_answers(ans_dir: Path, name: str, sub_path: Path):
    """(метрика, значение, значение константы, хуже константы?) или None, если ответов нет."""
    import json

    import numpy as np
    import pandas as pd
    from sklearn import metrics as skm

    csv, meta = ans_dir / f"{name}.csv", ans_dir / f"{name}.json"
    if not csv.exists() or not meta.exists() or not sub_path.exists():
        return None
    info = json.loads(meta.read_text(encoding="utf-8"))
    ans = pd.read_csv(csv, keep_default_na=False, na_values=[""])
    sub = pd.read_csv(sub_path, keep_default_na=False, na_values=[""])
    sub = sub.set_index(sub.columns[0]).reindex(ans["id"].values)
    y = ans["y"].values
    kind, metric = info["kind"], info["metric"]
    if kind == "proba":
        p = sub.iloc[:, 0].values.astype(float)
        yb = (y.astype(str) == str(info["positive"])).astype(int)
        val, const = skm.roc_auc_score(yb, p), 0.5
        return metric, val, const, val < const + 0.05
    if kind == "proba_columns":
        classes = info["classes"]
        P = np.clip(sub[classes].values.astype(float), 1e-7, 1)
        P = P / P.sum(axis=1, keepdims=True)
        yi = np.array([classes.index(str(v)) for v in y])
        val = skm.log_loss(yi, P, labels=list(range(len(classes))))
        prior = np.bincount(yi, minlength=len(classes)) / len(yi)
        const = skm.log_loss(yi, np.tile(prior, (len(yi), 1)), labels=list(range(len(classes))))
        return metric, val, const, val > const
    if kind == "label":
        pred = sub.iloc[:, 0].astype(str).values
        val = skm.f1_score(y.astype(str), pred, average="macro")
        mode = pd.Series(y.astype(str)).mode().iloc[0]
        const = skm.f1_score(y.astype(str), np.full(len(y), mode), average="macro")
        return metric, val, const, val <= const
    pred = sub.iloc[:, 0].values.astype(float)
    yv = y.astype(float)
    if metric == "mae":
        val, const = float(np.mean(np.abs(yv - pred))), float(np.mean(np.abs(yv - np.median(yv))))
    else:
        val, const = float(np.sqrt(np.mean((yv - pred) ** 2))), float(np.std(yv))
    return metric, val, const, val >= const


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=120)
    ap.add_argument("--llm", default="off")
    ap.add_argument("--only", default="")
    ap.add_argument("--src", default=str(ROOT / "data" / "private_like"))
    args = ap.parse_args()
    if args.llm == "real":
        try:
            from dotenv import load_dotenv

            load_dotenv(ROOT / ".env", override=False)  # ключ только в окружении процесса, не печатается
        except Exception as e:  # noqa: BLE001
            print("python-dotenv не найден:", e)
    tasks = sorted(p for p in Path(args.src).iterdir() if (p / "task.md").exists())
    if args.only:
        tasks = [t for t in tasks if args.only in t.name]
    rows = []
    for t in tasks:
        work = RUNS / f"syn_{t.name}"
        if work.exists():
            shutil.rmtree(work)
        shutil.copytree(t, work)
        for f in list((ROOT / "solution").glob("*.py")) + [ROOT / "solution" / "requirements.txt"]:
            shutil.copy(f, work / f.name)
        env = {**os.environ, "TIME_BUDGET_SEC": str(args.budget), "LLM_MODE": args.llm, "N_JOBS": "4", "PYTHONIOENCODING": "utf-8"}
        env.pop("DEBUG_SUBSAMPLE", None)
        t0 = time.time()
        with open(work / "run.log", "w", encoding="utf-8") as log:
            code = subprocess.call([PY, "-u", "solution.py", "task.md"], cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
        elapsed = time.time() - t0
        sub = work / "submission.csv"
        status = "NO_SUBMISSION"
        if sub.exists():
            sample = next(work.rglob("sample_submission.csv"), None)
            train = next(work.rglob("train.csv"), None)
            if sample is not None:
                r = subprocess.run([PY, str(ROOT / "scripts" / "check_submission.py"), str(sub), str(sample), str(train)],
                                   capture_output=True, text=True, encoding="utf-8", errors="replace")
                status = "VALID" if "RESULT: OK" in r.stdout else "INVALID"
            else:
                status = "WRITTEN(no sample)"
        final = ""
        try:
            for line in (work / "run.log").read_text(encoding="utf-8", errors="replace").splitlines():
                if "ИТОГ:" in line:
                    final = line.split("ИТОГ:")[1].strip()[:160]
                if "Traceback" in line or "[E]" in line:
                    status += "+ERRORS_IN_LOG"
                    break
        except Exception:  # noqa: BLE001
            pass
        # оценка на спрятанных ответах (мини-зоопарк): ловит ошибки формата/положительного класса, которых CV не видит
        test_score = ""
        try:
            ts = score_answers(Path(args.src) / "_answers", t.name, sub)
            if ts is not None:
                test_score = f"test {ts[0]}={ts[1]:.4f} (константа {ts[2]:.4f})"
                if ts[3]:
                    status += "+WORSE_THAN_CONST"
        except Exception as e:  # noqa: BLE001
            test_score = f"оценка не удалась: {e}"
        rows.append((t.name, code, f"{elapsed:.0f}s", status, final, test_score))
        print(f"[{t.name}] exit={code} {elapsed:.0f}s {status} | {final} | {test_score}")
    print("\nСВОДКА")
    for r in rows:
        print(" | ".join(str(x) for x in r))
    bad = [r for r in rows if not r[3].startswith("VALID")]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
