"""Gemini access: structured output with repair-retry and a fallback model, plus the tool-calling model.

Reliability ladder for every structured call
--------------------------------------------
1. primary model
2. primary model again, with the validation/parse error appended ("repair" prompt)
3. fallback model (cheaper / different failure profile)
4. fallback model again with the repair prompt
-> otherwise LLMFailure, which the calling node turns into a graceful degradation.
"""
from __future__ import annotations

import asyncio
import re
from functools import lru_cache
from typing import Callable, TypeVar

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

from .config import get_settings

T = TypeVar("T", bound=BaseModel)


class LLMFailure(Exception):
    """Every model/attempt failed to produce valid structured output."""


_TRANSIENT = re.compile(r"429|RESOURCE_EXHAUSTED|quota|rate.?limit|too many requests|503|UNAVAILABLE|overloaded|timed? ?out", re.I)
_sleep = asyncio.sleep          # indirection so tests can run without real waiting
MAX_TOTAL_BACKOFF = 90.0        # never spend more than this waiting inside one structured call


def is_transient(text: str) -> bool:
    """Rate limit / overload / timeout: waiting helps, rewriting the prompt does not."""
    return bool(_TRANSIENT.search(text or ""))


def _backoff_delay(text: str, n: int) -> float:
    """Honour Gemini's own 'retry in 23.4s' hint when present, else exponential 4s, 8s, 16s (cap 45s)."""
    m = re.search(r"retry(?:\s+in|Delay\W+)\s*([0-9.]+)\s*s", text or "", re.I)
    return min(float(m.group(1)) + 1 if m else 4 * 2 ** (n - 1), 45.0)


@lru_cache(maxsize=8)
def _chat(model: str, temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    s = get_settings()
    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=s.google_api_key,
        temperature=temperature,
        max_retries=2,          # transport-level retries (HTTP 429/5xx); our ladder handles bad output
        timeout=s.llm_timeout,
    )


_semaphore: asyncio.Semaphore | None = None


def _sem() -> asyncio.Semaphore:
    """Cap concurrent Gemini calls (parallel Send branches would otherwise burst the rate limit)."""
    global _semaphore
    if _semaphore is None:
        _semaphore = asyncio.Semaphore(get_settings().llm_max_concurrency)
    return _semaphore


async def structured_call(
    schema: type[T],
    messages: list[BaseMessage],
    *,
    task: str,
    validate: Callable[[T], None] | None = None,
) -> tuple[T, dict]:
    """Ask Gemini for ``schema``. ``validate`` may raise ValueError to trigger a repair retry.

    Returns (parsed_object, meta) where meta = {task, model, attempts, fallback_used}.
    """
    s = get_settings()
    ladder = [(s.primary_model, False), (s.primary_model, True), (s.fallback_model, False), (s.fallback_model, True)]
    last_error = ""
    last_transient = False
    waited = 0.0
    attempts = 0
    for model, is_repair in ladder:
        if is_repair and not last_error:
            continue
        attempts += 1
        prompt = list(messages)
        if is_repair and not last_transient:   # a rate limit is not the model's mistake: just retry the same prompt
            prompt.append(
                HumanMessage(
                    content=f"Your previous answer was rejected: {last_error}\n"
                    "Return a corrected answer that follows the schema and the instructions exactly."
                )
            )
        try:
            runnable: Runnable = _chat(model).with_structured_output(schema, include_raw=True)
            async with _sem():
                out = await asyncio.wait_for(runnable.ainvoke(prompt), timeout=s.llm_timeout)
            parsed = out.get("parsed") if isinstance(out, dict) else out
            if parsed is None:
                raise ValueError(f"unparseable model output: {out.get('parsing_error') if isinstance(out, dict) else ''}")
            if validate:
                validate(parsed)
            return parsed, {
                "task": task,
                "model": model,
                "attempts": attempts,
                "fallback_used": model == s.fallback_model and model != s.primary_model,
            }
        except Exception as exc:  # noqa: BLE001 - any failure moves us down the ladder
            last_error = f"{type(exc).__name__}: {str(exc)[:300]}"
            last_transient = is_transient(last_error)
            if last_transient and waited < MAX_TOTAL_BACKOFF and attempts < len(ladder):
                delay = min(_backoff_delay(str(exc), attempts), MAX_TOTAL_BACKOFF - waited)
                waited += delay
                await _sleep(delay)
    raise LLMFailure(f"{task}: all attempts failed ({last_error})")


def get_tool_model(tools: list) -> Runnable:
    """Primary model with tools bound; falls back to the lite model if the primary call errors."""
    s = get_settings()
    primary = _chat(s.primary_model).bind_tools(tools)
    fallback = _chat(s.fallback_model).bind_tools(tools)
    return primary.with_fallbacks([fallback])