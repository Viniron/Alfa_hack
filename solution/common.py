"""Общие утилиты: логирование, бюджет времени, журнал экспериментов, безопасные обёртки."""
from __future__ import annotations

import json
import logging
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable

LOG = logging.getLogger("agent")


def setup_logging(work_dir: Path) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s [%(levelname).1s] %(message)s", "%H:%M:%S")
    LOG.setLevel(logging.INFO)
    LOG.handlers.clear()
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    LOG.addHandler(sh)
    try:
        fh = logging.FileHandler(work_dir / "agent.log", encoding="utf-8")
        fh.setFormatter(fmt)
        LOG.addHandler(fh)
    except Exception:  # noqa: BLE001
        pass


def env_int(name: str, default: int) -> int:
    try:
        v = os.getenv(name, "")
        return int(v) if v.strip() else default
    except ValueError:
        return default


def env_float(name: str, default: float) -> float:
    try:
        v = os.getenv(name, "")
        return float(v) if v.strip() else default
    except ValueError:
        return default


def available_cpus() -> int:
    """Число доступных CPU с учётом affinity и cgroup-квоты Docker (--cpus)."""
    cpu = os.cpu_count() or 4
    try:
        cpu = min(cpu, len(os.sched_getaffinity(0)))  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass
    for path in ("/sys/fs/cgroup/cpu.max", "/sys/fs/cgroup/cpu/cpu.cfs_quota_us"):
        try:
            with open(path, encoding="utf-8") as f:
                parts = f.read().split()
            if path.endswith("cpu.max"):
                if parts and parts[0] != "max":
                    quota, period = float(parts[0]), float(parts[1]) if len(parts) > 1 else 100000.0
                    cpu = min(cpu, max(1, int(round(quota / period))))
            else:
                quota = float(parts[0])
                if quota > 0:
                    with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us", encoding="utf-8") as f2:
                        period = float(f2.read().strip() or 100000)
                    cpu = min(cpu, max(1, int(round(quota / period))))
        except Exception:  # noqa: BLE001
            continue
    return max(1, min(cpu, 32))


def n_jobs() -> int:
    cpu = available_cpus()
    return max(1, min(env_int("N_JOBS", cpu), cpu))


class Budget:
    """Таймер общего бюджета. reserve — секунды, которые нужно оставить на финал."""

    def __init__(self, total_sec: float, reserve_sec: float):
        self.start = time.time()
        self.total = float(total_sec)
        self.reserve = float(reserve_sec)

    def elapsed(self) -> float:
        return time.time() - self.start

    def remaining(self) -> float:
        return self.total - self.elapsed()

    def remaining_for_research(self) -> float:
        return self.remaining() - self.reserve

    def fraction_used(self) -> float:
        return min(1.0, self.elapsed() / max(1.0, self.total))

    def has(self, need_sec: float) -> bool:
        return self.remaining_for_research() > need_sec

    def __repr__(self) -> str:
        return f"Budget(elapsed={self.elapsed():.0f}s, remaining={self.remaining():.0f}s)"


class ExperimentLog:
    """JSONL-журнал экспериментов в каталоге работы агента."""

    def __init__(self, path: Path):
        self.path = path
        self.records: list[dict[str, Any]] = []
        path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, rec: dict[str, Any]) -> None:
        rec = dict(rec)
        rec.setdefault("ts", time.strftime("%Y-%m-%d %H:%M:%S"))
        self.records.append(rec)
        try:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=_json_default) + "\n")
        except Exception:  # noqa: BLE001
            LOG.warning("не удалось записать журнал экспериментов")

    def summary(self, max_items: int = 30) -> list[dict[str, Any]]:
        keys = ("name", "status", "score", "best_before", "elapsed", "note")
        out = []
        for r in self.records[-max_items:]:
            out.append({k: r.get(k) for k in keys if k in r})
        return out


def _json_default(o: Any) -> Any:
    try:
        import numpy as np

        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except Exception:  # noqa: BLE001
        pass
    return str(o)


def safe_call(name: str, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[bool, Any]:
    """Выполняет fn, ловит ЛЮБОЕ исключение. Возвращает (ok, result_or_error_text)."""
    try:
        return True, fn(*args, **kwargs)
    except MemoryError:
        LOG.error("%s: MemoryError", name)
        return False, "MemoryError"
    except Exception as e:  # noqa: BLE001
        LOG.error("%s: %s\n%s", name, e, traceback.format_exc(limit=5))
        return False, f"{type(e).__name__}: {e}"


def mem_info() -> str:
    try:
        import psutil

        vm = psutil.virtual_memory()
        p = psutil.Process().memory_info().rss / 1e9
        return f"rss={p:.1f}GB avail={vm.available/1e9:.1f}GB"
    except Exception:  # noqa: BLE001
        return "mem=?"
