"""Runtime patches for the stock `datus-agent` wheel from PyPI (nothing on disk is modified).

Applied by launcher.py inside the Datus process, before Datus starts:

1. Azure OpenAI as an "official" OpenAI endpoint. Datus uses the Responses API only for
   api.openai.com; every other host goes through LiteLLM chat/completions, which Azure rejects
   for reasoning models with function tools (400 "use /v1/responses"). We make
   `is_official_openai_endpoint` also accept our Azure host(s).
2. A shared TPM/RPM limiter (custom_agents.ratelimit) in front of every httpx request to those
   hosts, with in-place retry on 429 (honours retry-after), so Datus never sees a 429.

Hosts come from AZURE_API_BASE (+ optional DATUS_EXTRA_AZURE_HOSTS, comma separated).
"""
from __future__ import annotations

import json
import os
import sys
from importlib import import_module
from urllib.parse import urlparse

MAX_429_RETRIES = 12
_limiters: dict[str, object] = {}


def azure_hosts() -> set[str]:
    hosts = {h.strip().lower() for h in os.environ.get("DATUS_EXTRA_AZURE_HOSTS", "").split(",") if h.strip()}
    base = os.environ.get("AZURE_API_BASE", "")
    if base:
        host = urlparse(base if "//" in base else "https://" + base).hostname
        if host:
            hosts.add(host.lower())
    return hosts


def patch_official_endpoint(hosts: set[str]) -> None:
    for modname in ("datus.models.litellm_adapter", "datus.models.openai_compatible"):
        mod = import_module(modname)
        orig = mod.is_official_openai_endpoint

        def patched(provider, base_url, _orig=orig):
            if provider == "openai" and base_url:
                try:
                    if (urlparse(base_url).hostname or "").lower() in hosts:
                        return True
                except Exception:
                    pass
            return _orig(provider, base_url)

        mod.is_official_openai_endpoint = patched


def _limiter_for(request):
    from custom_agents.ratelimit import SharedLimiter

    name = "unknown"
    try:
        name = str(json.loads(request.content).get("model") or request.url.host)
    except Exception:
        name = request.url.host
    if name not in _limiters:
        _limiters[name] = SharedLimiter(name)
    return _limiters[name]


def _estimate(request) -> int:
    from custom_agents.ratelimit import estimate_tokens

    try:
        return estimate_tokens(request.content)
    except Exception:
        return estimate_tokens(None, reserve=20_000)


def _retry_wait(resp) -> float:
    try:
        return max(1.0, float(resp.headers.get("retry-after", "") or 20))
    except ValueError:
        return 20.0


def patch_rate_limit(hosts: set[str]) -> None:
    import httpx

    orig_async, orig_sync = httpx.AsyncClient.send, httpx.Client.send

    async def asend(self, request, **kw):
        if (request.url.host or "").lower() not in hosts:
            return await orig_async(self, request, **kw)
        lim, est = _limiter_for(request), _estimate(request)
        for attempt in range(MAX_429_RETRIES + 1):
            rid = await lim.aacquire(est)
            try:
                resp = await orig_async(self, request, **kw)
            except BaseException:
                await lim.asettle(rid, 0)
                raise
            if resp.status_code != 429 or attempt == MAX_429_RETRIES:
                return resp
            wait = _retry_wait(resp)
            print(f"[datus-limiter] 429, waiting {wait:.0f}s (attempt {attempt})", file=sys.stderr, flush=True)
            await resp.aread()
            await resp.aclose()
            await lim.asettle(rid, 0)
            await lim.apenalize(wait)

    def send(self, request, **kw):
        if (request.url.host or "").lower() not in hosts:
            return orig_sync(self, request, **kw)
        lim, est = _limiter_for(request), _estimate(request)
        for attempt in range(MAX_429_RETRIES + 1):
            rid = lim.acquire(est)
            try:
                resp = orig_sync(self, request, **kw)
            except BaseException:
                lim.settle(rid, 0)
                raise
            if resp.status_code != 429 or attempt == MAX_429_RETRIES:
                return resp
            wait = _retry_wait(resp)
            print(f"[datus-limiter] 429, waiting {wait:.0f}s (attempt {attempt})", file=sys.stderr, flush=True)
            resp.read()
            resp.close()
            lim.settle(rid, 0)
            lim.penalize(wait)

    httpx.AsyncClient.send = asend
    httpx.Client.send = send


def install() -> set[str]:
    hosts = azure_hosts()
    if hosts:
        patch_official_endpoint(hosts)
        patch_rate_limit(hosts)
    return hosts
