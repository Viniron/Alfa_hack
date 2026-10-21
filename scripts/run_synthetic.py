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
        rows.append((t.name, code, f"{elapsed:.0f}s", status, final))
        print(f"[{t.name}] exit={code} {elapsed:.0f}s {status} | {final}")
    print("\nСВОДКА")
    for r in rows:
        print(" | ".join(str(x) for x in r))
    bad = [r for r in rows if not r[3].startswith("VALID")]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
