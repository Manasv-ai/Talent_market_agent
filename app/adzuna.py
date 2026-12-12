"""Async Adzuna client: pacing, retries with backoff, and normalisation of raw results.

Failure handling
----------------
* timeouts / network errors / HTTP 5xx / HTTP 429  -> retried with exponential backoff
  (honouring ``Retry-After`` up to 20 s), then raised as a *retryable* AdzunaError
* HTTP 401/403 (bad credentials) and other 4xx     -> raised immediately, not retried
* error messages never include the request URL, so the API key cannot leak into logs
"""
from __future__ import annotations

import asyncio
import random
import time
from typing import Any, Awaitable, Callable

import httpx

from .config import get_settings
from .state import Posting
from .text_utils import strip_html

BASE_URL = "https://api.adzuna.com/v1/api/jobs"


class AdzunaError(Exception):
    def __init__(self, message: str, *, retryable: bool = False, status: int | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.status = status


class AdzunaClient:
    def __init__(
        self,
        app_id: str,
        app_key: str,
        *,
        timeout: float = 15.0,
        min_interval: float = 0.6,
        max_attempts: int = 4,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        self._app_id = app_id
        self._app_key = app_key
        self._min_interval = min_interval
        self._max_attempts = max_attempts
        self._sleep = sleep
        self._http = httpx.AsyncClient(timeout=timeout, transport=transport)
        self._lock = asyncio.Lock()
        self._last_call = 0.0

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _pace(self) -> None:
        """Serialise calls and keep a minimum gap so we stay under Adzuna's per-minute quota."""
        async with self._lock:
            wait = self._min_interval - (time.monotonic() - self._last_call)
            if wait > 0:
                await self._sleep(wait)
            self._last_call = time.monotonic()

    async def search(self, country: str, page: int, params: dict[str, Any]) -> dict[str, Any]:
        url = f"{BASE_URL}/{country}/search/{page}"
        query = {
            "app_id": self._app_id,
            "app_key": self._app_key,
            "results_per_page": 50,
            "content-type": "application/json",
            **{k: v for k, v in params.items() if v not in (None, "", 0)},
        }
        last_error: AdzunaError | None = None
        for attempt in range(1, self._max_attempts + 1):
            await self._pace()
            retry_after = 0.0
            try:
                resp = await self._http.get(url, params=query)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = AdzunaError(f"network problem ({type(exc).__name__})", retryable=True)
            else:
                code = resp.status_code
                if code == 200:
                    try:
                        return resp.json()
                    except ValueError:
                        last_error = AdzunaError("Adzuna returned invalid JSON", retryable=True)
                elif code in (401, 403):
                    raise AdzunaError("Adzuna rejected the API credentials", status=code)
                elif code == 429 or code >= 500:
                    last_error = AdzunaError(
                        "Adzuna rate limit reached" if code == 429 else f"Adzuna server error ({code})",
                        retryable=True,
                        status=code,
                    )
                    try:
                        retry_after = min(float(resp.headers.get("Retry-After", 0)), 20.0)
                    except ValueError:
                        retry_after = 0.0
                else:
                    raise AdzunaError(f"Adzuna rejected the request ({code}): {strip_html(resp.text)[:160]}", status=code)
            if attempt < self._max_attempts:
                backoff = min(2 ** attempt, 16) + random.uniform(0, 0.5)
                await self._sleep(max(backoff, retry_after))
        assert last_error is not None
        raise last_error


def to_posting(raw: dict[str, Any], country: str) -> Posting:
    """Map one raw Adzuna result to our Posting type (HTML stripped, flags coerced)."""

    def num(v: Any) -> float | None:
        try:
            return float(v) if v not in (None, "") else None
        except (TypeError, ValueError):
            return None

    return Posting(
        id=f"{country}:{raw.get('id')}",
        title=strip_html(raw.get("title")),
        company=strip_html((raw.get("company") or {}).get("display_name")) or "Unknown",
        location=strip_html((raw.get("location") or {}).get("display_name")),
        created=raw.get("created"),
        description=strip_html(raw.get("description"))[:700],
        salary_min=num(raw.get("salary_min")),
        salary_max=num(raw.get("salary_max")),
        salary_is_predicted=str(raw.get("salary_is_predicted", "0")) == "1",
        contract_type=raw.get("contract_type"),
        contract_time=raw.get("contract_time"),
        category=(raw.get("category") or {}).get("label"),
        url=raw.get("redirect_url"),
    )


_client: AdzunaClient | None = None


def get_client() -> AdzunaClient:
    global _client
    if _client is None:
        s = get_settings()
        _client = AdzunaClient(
            s.adzuna_app_id, s.adzuna_app_key, timeout=s.http_timeout, min_interval=s.adzuna_min_interval
        )
    return _client


def set_client(client: AdzunaClient | None) -> None:
    """Test hook / shutdown hook."""
    global _client
    _client = client
