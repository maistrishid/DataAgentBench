"""Thin LLM client shared by all roles: Azure OpenAI, chat.completions or Responses API (USE_RESPONSES_API=1).

Messages use the chat format ({"role", "content", "tool_calls", "tool_call_id"}). `chat()` returns the
assistant message as a plain dict in the same format, so one loop works for both APIs. Every call is
appended to <trace>/llm_calls.jsonl with role, model, duration and token usage.
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from openai import AzureOpenAI, BadRequestError


class LLM:
    def __init__(self, log_path: Path):
        load_dotenv()
        self.client = AzureOpenAI(api_key=os.getenv("AZURE_API_KEY"),
                                  api_version=os.getenv("AZURE_API_VERSION"),
                                  azure_endpoint=os.getenv("AZURE_API_BASE"))
        self.use_responses = os.getenv("USE_RESPONSES_API", "").strip().lower() in ("1", "true", "yes")
        self.log_path = log_path
        self._lock = threading.Lock()
        self.calls = Counter()      # model -> number of calls
        self.tokens = Counter()     # model -> total tokens

    # ---- Responses API adapters -------------------------------------------------------------
    @staticmethod
    def _responses_input(messages):
        items = []
        for m in messages:
            role = m["role"]
            if role == "system":
                continue
            if role == "tool":
                items.append({"type": "function_call_output", "call_id": m["tool_call_id"], "output": m["content"]})
            elif role == "assistant":
                if m.get("content"):
                    items.append({"role": "assistant", "content": m["content"]})
                for c in m.get("tool_calls") or []:
                    items.append({"type": "function_call", "call_id": c["id"],
                                  "name": c["function"]["name"], "arguments": c["function"]["arguments"]})
            else:
                items.append({"role": "user", "content": m["content"]})
        return items

    @staticmethod
    def _responses_tools(tools):
        out = []
        for t in tools or []:
            fn = t["function"]
            out.append({"type": "function", "name": fn["name"], "description": fn.get("description", ""),
                        "parameters": fn["parameters"], "strict": False})
        return out

    def _call(self, model, messages, tools):
        if self.use_responses:
            kw = {}
            system = [m["content"] for m in messages if m["role"] == "system"]
            if system:
                kw["instructions"] = system[0]
            if tools:
                kw["tools"] = self._responses_tools(tools)
            r = self.client.responses.create(model=model, input=self._responses_input(messages),
                                             store=False, timeout=600, **kw)
            calls = [{"id": it.call_id, "type": "function",
                      "function": {"name": it.name, "arguments": it.arguments}}
                     for it in r.output if it.type == "function_call"]
            msg = {"role": "assistant", "content": (r.output_text or None) if not calls else None}
            if calls:
                msg["tool_calls"] = calls
            usage = getattr(r, "usage", None)
            return msg, (usage.total_tokens if usage else 0), r.to_dict()
        kw = {"tools": tools} if tools else {}
        r = self.client.chat.completions.create(model=model, messages=messages, timeout=600, **kw)
        m = r.choices[0].message
        msg = {"role": "assistant", "content": m.content}
        if m.tool_calls:
            msg["tool_calls"] = [{"id": c.id, "type": "function",
                                  "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                 for c in m.tool_calls]
        return msg, (r.usage.total_tokens if r.usage else 0), r.to_dict()

    def chat(self, model: str, messages: list, tools: list | None = None, role: str = "") -> dict:
        start, last = time.time(), None
        for attempt in range(3):
            try:
                msg, total, raw = self._call(model, messages, tools)
                break
            except Exception as e:  # noqa: BLE001
                last = e
                if isinstance(e, BadRequestError) or attempt == 2:
                    raise
                time.sleep(30 * (attempt + 1))
        with self._lock:
            self.calls[model] += 1
            self.tokens[model] += total
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"role": role, "model": model, "duration": round(time.time() - start, 2),
                                    "total_tokens": total, "n_messages": len(messages), "response": raw},
                                   ensure_ascii=False, default=str) + "\n")
        return msg

    @property
    def total_calls(self) -> int:
        return sum(self.calls.values())


def extract_json(text: str | None) -> dict:
    """Parse the first JSON object in a model reply (tolerates ```json fences and surrounding prose)."""
    if not text:
        return {}
    s = text.strip()
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        return {}
    try:
        return json.loads(s[i:j + 1])
    except json.JSONDecodeError:
        return {}
