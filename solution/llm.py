"""LLM-слой. Режимы: LLM_MODE=real|mock|off.

- real: клиент OpenAI() без аргументов (env OPENAI_BASE_URL / OPENAI_API_KEY), модель из OPENAI_MODEL.
- mock: заранее заготовленные разумные ответы (локальная отладка, токены не тратятся).
- off: любой запрос возвращает None → вызывающий код использует эвристику.
Все ошибки проглатываются: падение прокси никогда не роняет решение.
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any

from common import LOG, env_int

_CLIENT = None
_CALLS = 0
_FAILS = 0
MAX_CALLS = env_int("LLM_MAX_CALLS", 15)
MAX_FAILS = 3
TIMEOUT = 120.0  # рассуждающая модель может думать ~60 с над планом
USAGE: dict[str, int] = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}


def mode() -> str:
    m = os.getenv("LLM_MODE", "").strip().lower()
    if m in ("real", "mock", "off"):
        return m
    return "real" if os.getenv("OPENAI_API_KEY") else "off"


def model_name() -> str:
    return os.getenv("OPENAI_MODEL", "qwen/qwen3.8-27b")


def _client():
    global _CLIENT
    if _CLIENT is None:
        from openai import OpenAI

        _CLIENT = OpenAI(timeout=TIMEOUT, max_retries=0)
    return _CLIENT


def extract_json(text: str) -> dict[str, Any] | None:
    """Устойчиво вырезает первый JSON-объект из текста (в т.ч. из ```json-блоков и <think>)."""
    if not text:
        return None
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    candidates = [m.group(1)] if m else []
    start = text.find("{")
    if start >= 0:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start : i + 1])
                    break
    for c in candidates:
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            # частые огрехи: хвостовые запятые, одинарные кавычки
            c2 = re.sub(r",\s*([}\]])", r"\1", c).replace("'", '"')
            try:
                obj = json.loads(c2)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    return None


REASONING_HEADROOM = env_int("LLM_REASONING_HEADROOM", 3000)  # Qwen3 тратит до ~2500 completion-токенов на рассуждения


def ask_json(purpose: str, system: str, user: str, mock_answer: dict[str, Any] | None = None,
             max_tokens: int = 1200) -> dict[str, Any] | None:
    """Запрос к LLM с ответом строго в JSON. None → использовать эвристику.
    max_tokens — на сам ответ; к нему добавляется запас на скрытые рассуждения модели (reasoning_content).
    Если ответ обрезан по длине — один повтор с удвоенным лимитом."""
    global _CALLS, _FAILS
    m = mode()
    if m == "off":
        return None
    if m == "mock":
        LOG.info("LLM[mock] %s -> заготовленный ответ", purpose)
        return mock_answer
    if _CALLS >= MAX_CALLS or _FAILS >= MAX_FAILS:
        LOG.info("LLM: лимит вызовов/ошибок исчерпан, эвристика (%s)", purpose)
        return None
    limit = max_tokens + REASONING_HEADROOM
    for attempt in range(2):
        _CALLS += 1
        USAGE["calls"] += 1
        try:
            t0 = time.time()
            resp = _client().chat.completions.create(
                model=model_name(),
                messages=[{"role": "system", "content": system + "\nОтвечай ТОЛЬКО одним JSON-объектом без пояснений. "
                           "Думай кратко."},
                          {"role": "user", "content": user}],
                temperature=0.1,
                max_tokens=limit,
            )
            choice = resp.choices[0]
            text = choice.message.content or ""
            finish = getattr(choice, "finish_reason", None)
            try:
                USAGE["prompt_tokens"] += int(resp.usage.prompt_tokens or 0)
                USAGE["completion_tokens"] += int(resp.usage.completion_tokens or 0)
            except Exception:  # noqa: BLE001
                pass
            obj = extract_json(text)
            LOG.info("LLM[real] %s: %.1fs, finish=%s, json=%s, tokens=%s", purpose, time.time() - t0, finish,
                     obj is not None, getattr(resp.usage, "completion_tokens", "?"))
            if obj is not None:
                return obj
            LOG.warning("LLM ответ без JSON (%s): %s", purpose, text[:200].replace("\n", " "))
            if finish == "length":
                limit *= 2  # обрезано рассуждениями — повторяем с удвоенным лимитом
                continue
        except Exception as e:  # noqa: BLE001
            _FAILS += 1
            msg = str(e)
            LOG.warning("LLM ошибка (%s, попытка %d): %s", purpose, attempt + 1, msg[:200])
            if "budget" in msg.lower():
                _FAILS = MAX_FAILS  # бюджет кончился — больше не пробуем
                return None
            time.sleep(2)
    return None


def usage_summary() -> str:
    return (f"llm_mode={mode()} calls={USAGE['calls']} "
            f"prompt_tok={USAGE['prompt_tokens']} completion_tok={USAGE['completion_tokens']}")
