"""The agent loop: send messages to a model, run the tools it asks for, repeat.

One OpenAI-compatible chat call works for both providers:

- ``groq``: hosted gpt-oss-20b (needs ``GROQ_API_KEY`` in the environment);
- ``ollama``: a local model such as granite4:3b (no key).

The loop stops when the model replies without a tool call, or after
``MAX_AGENT_TURNS`` model turns.
"""

from __future__ import annotations

import contextlib
import io
import json
import time
import urllib.error
import urllib.request
from typing import Any, Callable

MAX_AGENT_TURNS = 8
MAX_TOKENS = 2048
PROVIDERS = {
    "ollama": "http://localhost:11434/v1",
    "groq": "https://api.groq.com/openai/v1",
}


class DailyLimitReached(RuntimeError):
    """The provider's daily quota is used up."""


def json_safe(value: Any) -> Any:
    """Turn tuples into lists so a result can be written as JSON."""

    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    return value


def chat(base_url: str, api_key: str, model: str, messages: list, tools: list) -> dict[str, Any]:
    """One chat call at temperature 0, retrying on rate limits and server errors."""

    payload = json.dumps({
        "model": model, "messages": messages, "tools": tools, "tool_choice": "auto",
        "temperature": 0, "max_tokens": MAX_TOKENS, "stream": False,
    }).encode("utf-8")
    for attempt in range(8):
        request = urllib.request.Request(
            f"{base_url}/chat/completions", data=payload, method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}",
                     "User-Agent": "meal-agent/1.0"},
        )
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                body = json.loads(response.read().decode("utf-8"))
            choice = body["choices"][0]
            return {**choice["message"], "finish_reason": choice.get("finish_reason"), "usage": body.get("usage") or {}}
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:300]
            if error.code == 429 and "per day" in detail.lower():
                raise DailyLimitReached(detail)
            if error.code in (429, 500, 502, 503) and attempt < 7:
                wait = float(error.headers.get("retry-after") or 2 ** attempt)
                time.sleep(min(wait + 1, 90))
                continue
            raise RuntimeError(f"HTTP {error.code}: {detail}") from error
    raise RuntimeError("retries exhausted")


def clean_assistant_message(message: dict[str, Any], turn: int) -> dict[str, Any]:
    """Keep only OpenAI-compatible fields and add tool-call IDs if the provider left them out."""

    clean: dict[str, Any] = {"role": "assistant", "content": message.get("content")}
    calls = []
    for index, call in enumerate(message.get("tool_calls") or []):
        arguments = call["function"].get("arguments") or {}
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments)
        calls.append({"id": call.get("id") or f"turn-{turn}-call-{index}", "type": "function",
                      "function": {"name": call["function"]["name"], "arguments": arguments}})
    if calls:
        clean["tool_calls"] = calls
    return clean


def run_loop(prompt: str, session: Any, system: str, tools: list,
             call_model: Callable[[list], dict[str, Any]]) -> dict[str, Any]:
    """Run one request. ``session.call(name, arguments)`` executes a tool and records it."""

    messages: list[dict[str, Any]] = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    final_text, api_error, turns, truncated = None, None, 0, 0
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    try:
        for turns in range(1, MAX_AGENT_TURNS + 1):
            response = call_model(messages)
            for key in usage:
                usage[key] += int((response.get("usage") or {}).get(key) or 0)
            truncated += response.get("finish_reason") == "length"
            messages.append(clean_assistant_message(response, turns))
            calls = response.get("tool_calls") or []
            if not calls:
                final_text = response.get("content")
                break
            for index, call in enumerate(calls):
                raw = call["function"].get("arguments") or {}
                try:
                    arguments = json.loads(raw) if isinstance(raw, str) else raw
                except (json.JSONDecodeError, TypeError):
                    arguments = {}
                with contextlib.redirect_stdout(io.StringIO()):  # hide BEACON backend prints
                    result = session.call(call["function"]["name"], arguments)
                messages.append({"role": "tool", "tool_call_id": call.get("id") or f"turn-{turns}-call-{index}",
                                 "content": json.dumps(json_safe(result))})
        else:
            api_error = f"Agent exceeded the {MAX_AGENT_TURNS}-turn limit."
    except DailyLimitReached:
        raise
    except Exception as error:  # recorded, not raised, so one failure does not stop an evaluation
        api_error = str(error)
    return {"final_text": final_text, "api_error": api_error, "agent_turns": turns,
            "truncated_turns": truncated, "usage": usage}
