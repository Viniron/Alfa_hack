"""Smoke-тест живого LLM-прокси. ЗАПУСКАЕТ ПОЛЬЗОВАТЕЛЬ (тратит токены Qwen, ~1 копейка).

Использование (из корня проекта, venv активирован или полный путь к python):
    python scripts/smoke_llm.py
Читает OPENAI_BASE_URL / OPENAI_API_KEY / OPENAI_MODEL из .env в корне проекта (ключ не печатается).
Проверяет: доступность прокси, что модель отвечает JSON-объектом, что наш парсер его извлекает.
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "solution"))

try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except Exception as e:  # noqa: BLE001
    print("python-dotenv не найден:", e)

os.environ["LLM_MODE"] = "real"
import llm  # noqa: E402

print("base_url задан:", bool(os.getenv("OPENAI_BASE_URL")), "| key задан:", bool(os.getenv("OPENAI_API_KEY")),
      "| модель:", llm.model_name())
t = time.time()
ans = llm.ask_json(
    "smoke",
    "Ты ассистент. Верни JSON.",
    'Верни JSON вида {"ok": true, "task_type": "regression", "metric": "rmse"} и ничего больше.',
    max_tokens=100,
)
print(f"ответ за {time.time() - t:.1f}s:", ans)
print(llm.usage_summary())
print("РЕЗУЛЬТАТ:", "OK" if ans and ans.get("ok") else "ПРОБЛЕМА — смотри сообщения выше")
