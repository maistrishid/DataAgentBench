"""Cross-process token/request limiter for one model deployment (sliding 60 s window).

State is a JSON file guarded by flock, so every process that targets the same deployment
(parallel workers of custom_agents.run, several agents) shares one budget. A request is
reserved with an estimate before it is sent; call `settle` to replace the estimate with the
real usage and `penalize` after a 429 (the server window is full: block our budget).

Env (same defaults for every agent):
  AZURE_LIMIT_TPM  tokens per minute budget   (default 100000; gpt-6-luna deployment: 125000)
  AZURE_LIMIT_RPM  requests per minute budget (default 100;    gpt-6-luna deployment: 125)
  AZURE_LIMIT_DIR  state directory            (default: system temp dir)
LABRAT_AZURE_TPM / LABRAT_AZURE_RPM are honoured as fallbacks.
"""
from __future__ import annotations

import asyncio
import fcntl
import json
import os
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Callable

WINDOW = 60.0


def _env_int(*names: str, default: int) -> int:
    for n in names:
        if os.environ.get(n):
            return int(os.environ[n])
    return default


def estimate_tokens(body: bytes | str | None, reserve: int = 1500) -> int:
    """Rough request cost: ~4 chars per token of the request body (measured on Datus/Azure
    Responses requests: 4.6) + output/reasoning reserve. A 429 is retried in place anyway."""
    n = len(body) if body else 0
    return int(n / float(os.environ.get("AZURE_LIMIT_CHARS_PER_TOKEN", "4.0"))) + reserve


class SharedLimiter:
    def __init__(self, deployment: str, tpm: int | None = None, rpm: int | None = None) -> None:
        d = Path(os.environ.get("AZURE_LIMIT_DIR", tempfile.gettempdir()))
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in deployment)
        self._path = d / f"dab_limit_{safe}.json"
        self._lock = d / f"dab_limit_{safe}.lock"
        self.tpm = tpm or _env_int("AZURE_LIMIT_TPM", "LABRAT_AZURE_TPM", default=100_000)
        self.rpm = rpm or _env_int("AZURE_LIMIT_RPM", "LABRAT_AZURE_RPM", default=100)

    def _locked(self, fn: Callable[[list[dict[str, Any]], float], Any]) -> Any:
        with open(self._lock, "a+") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            try:
                try:
                    entries = json.loads(self._path.read_text())
                except Exception:
                    entries = []
                now = time.time()
                entries = [e for e in entries if now - e["t"] < WINDOW]
                result = fn(entries, now)
                self._path.write_text(json.dumps(entries))
                return result
            finally:
                fcntl.flock(lf, fcntl.LOCK_UN)

    def _try_reserve(self, est: int, rid: str) -> float:
        def fn(entries: list[dict[str, Any]], now: float) -> float:
            used = sum(e["tok"] for e in entries)
            fits_tokens = used + est <= self.tpm or not entries
            fits_requests = len(entries) < self.rpm
            if fits_tokens and fits_requests:
                entries.append({"id": rid, "t": now, "tok": est})
                return 0.0
            oldest = min(e["t"] for e in entries)
            return max(0.5, oldest + WINDOW - now + 0.1)

        return self._locked(fn)

    def settle(self, rid: str, actual: int | None) -> None:
        def fn(entries: list[dict[str, Any]], now: float) -> None:
            for e in entries:
                if e["id"] == rid:
                    if actual is not None:
                        e["tok"] = actual
                    return

        self._locked(fn)

    def penalize(self, seconds: float) -> None:
        """After a 429: fill our whole budget for ``seconds``."""
        def fn(entries: list[dict[str, Any]], now: float) -> None:
            entries.append({"id": uuid.uuid4().hex, "t": now - WINDOW + seconds, "tok": self.tpm})

        self._locked(fn)

    def acquire(self, est: int) -> str:
        rid = uuid.uuid4().hex
        while True:
            wait = self._try_reserve(est, rid)
            if wait == 0.0:
                return rid
            time.sleep(min(wait, 10.0))

    async def aacquire(self, est: int) -> str:
        rid = uuid.uuid4().hex
        while True:
            wait = await asyncio.to_thread(self._try_reserve, est, rid)
            if wait == 0.0:
                return rid
            await asyncio.sleep(min(wait, 10.0))

    async def asettle(self, rid: str, actual: int | None) -> None:
        await asyncio.to_thread(self.settle, rid, actual)

    async def apenalize(self, seconds: float) -> None:
        await asyncio.to_thread(self.penalize, seconds)
