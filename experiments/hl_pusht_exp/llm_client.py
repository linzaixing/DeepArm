"""Local Strata OpenAI-compatible client (proxy bypassed, token usage tracked)."""
from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
URL = "http://127.0.0.1:8080/v1/chat/completions"
MODEL = "qwen4-35b-a3b-compact"


def image_data_url(path_or_bytes) -> str:
    raw = Path(path_or_bytes).read_bytes() if isinstance(path_or_bytes, (str, Path)) else path_or_bytes
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def chat(messages, max_tokens=4096, temperature=0.3, thinking=False, effort=None, budget_tokens=None, timeout=900):
    body = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": bool(thinking)},
    }
    if thinking:
        if effort is not None:
            body["reasoning_effort"] = effort
        if budget_tokens is not None and int(budget_tokens) > 0:
            body["reasoning_budget_tokens"] = int(budget_tokens)
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(URL, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    last_err = None
    for attempt in range(3):
        try:
            with OPENER.open(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            elapsed = time.perf_counter() - t0
            choice = payload.get("choices", [{}])[0]
            msg = choice.get("message", {})
            usage = payload.get("usage", {}) or {}
            details = usage.get("completion_tokens_details") or {}
            return {
                "ok": True,
                "content": msg.get("content") or "",
                "reasoning": msg.get("reasoning_content") or "",
                "finish_reason": choice.get("finish_reason"),
                "usage": {
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "reasoning_tokens": details.get("reasoning_tokens", 0),
                    "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                    "total_tokens": usage.get("total_tokens", 0),
                },
                "elapsed_s": round(elapsed, 3),
                "attempts": attempt + 1,
            }
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = str(exc)
            time.sleep(5.0 * (attempt + 1))
    return {
        "ok": False, "content": "", "reasoning": "", "finish_reason": "error",
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0,
                  "cached_tokens": 0, "total_tokens": 0},
        "elapsed_s": round(time.perf_counter() - t0, 3), "error": last_err, "attempts": 3,
    }
