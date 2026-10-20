"""Проверяет submission.csv против sample_submission.csv и test.csv.

Запуск: python scripts/check_submission.py <submission.csv> <sample_submission.csv> [train.csv]
Проверки: колонки, число строк, порядок id, нет NaN/inf, для классификации — классы из train.
"""
import sys

import numpy as np
import pandas as pd


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    sub = pd.read_csv(sys.argv[1], keep_default_na=False, na_values=[""])
    sample = pd.read_csv(sys.argv[2], keep_default_na=False, na_values=[""])
    train = pd.read_csv(sys.argv[3], keep_default_na=False, na_values=[""]) if len(sys.argv) > 3 else None
    ok = True

    def fail(msg):
        nonlocal ok
        ok = False
        print("FAIL:", msg)

    if list(sub.columns) != list(sample.columns):
        fail(f"колонки {list(sub.columns)} != {list(sample.columns)}")
    if len(sub) != len(sample):
        fail(f"строк {len(sub)} != {len(sample)}")
    id_col, tgt_col = sample.columns[0], sample.columns[1]
    if id_col in sub.columns:
        if sub[id_col].duplicated().any():
            fail("дубликаты id")
        if len(sub) == len(sample) and not (sub[id_col].values == sample[id_col].values).all():
            fail("порядок/набор id не совпадает с sample_submission")
    if tgt_col in sub.columns:
        col = sub[tgt_col]
        if col.isna().any():
            fail(f"NaN в {tgt_col}: {int(col.isna().sum())}")
        if pd.api.types.is_numeric_dtype(sample[tgt_col]):
            if not pd.api.types.is_numeric_dtype(col):
                fail(f"{tgt_col} не числовой")
            elif not np.isfinite(col.values.astype(float)).all():
                fail("inf в предсказаниях")
            else:
                print(f"числовой таргет: min={col.min():.4g} mean={col.mean():.4g} max={col.max():.4g}")
        else:
            vc = col.value_counts()
            print("распределение классов:\n", vc.to_string())
            if train is not None and tgt_col in train.columns:
                allowed = set(train[tgt_col].dropna().astype(str).unique())
                bad = set(col.astype(str).unique()) - allowed
                if bad:
                    fail(f"классы вне train: {bad}")
    print("RESULT:", "OK" if ok else "INVALID")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
