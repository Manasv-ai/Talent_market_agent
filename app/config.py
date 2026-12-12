"""Runtime settings, read from environment variables (and a local .env file)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    google_api_key: str
    primary_model: str
    fallback_model: str
    adzuna_app_id: str
    adzuna_app_key: str
    checkpoint_db: str
    # abuse protection
    runs_per_ip_per_hour: int
    requests_per_ip_per_minute: int
    max_concurrent_runs: int
    # agent tuning
    min_postings: int
    max_broaden_retries: int
    default_target_postings: int
    max_target_postings: int
    analysis_batch_size: int
    max_fetch_steps: int
    max_clarify_rounds: int
    llm_max_concurrency: int
    adzuna_min_interval: float
    http_timeout: float
    llm_timeout: float

    @property
    def gemini_configured(self) -> bool:
        return bool(self.google_api_key)

    @property
    def adzuna_configured(self) -> bool:
        return bool(self.adzuna_app_id and self.adzuna_app_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(
        google_api_key=os.getenv("GOOGLE_API_KEY", "").strip(),
        primary_model=os.getenv("GEMINI_PRIMARY_MODEL", "gemini-2.5-flash"),
        fallback_model=os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash-lite"),
        adzuna_app_id=os.getenv("ADZUNA_APP_ID", "").strip(),
        adzuna_app_key=os.getenv("ADZUNA_APP_KEY", "").strip(),
        checkpoint_db=os.getenv("CHECKPOINT_DB", "./data/checkpoints.sqlite"),
        runs_per_ip_per_hour=_int("RUNS_PER_IP_PER_HOUR", 6),
        requests_per_ip_per_minute=_int("REQUESTS_PER_IP_PER_MINUTE", 120),
        max_concurrent_runs=_int("MAX_CONCURRENT_RUNS", 3),
        min_postings=_int("MIN_POSTINGS", 20),
        max_broaden_retries=_int("MAX_BROADEN_RETRIES", 2),
        default_target_postings=_int("DEFAULT_TARGET_POSTINGS", 100),
        max_target_postings=_int("MAX_TARGET_POSTINGS", 300),
        analysis_batch_size=_int("ANALYSIS_BATCH_SIZE", 50),
        max_fetch_steps=_int("MAX_FETCH_STEPS", 10),
        max_clarify_rounds=_int("MAX_CLARIFY_ROUNDS", 2),
        llm_max_concurrency=_int("LLM_MAX_CONCURRENCY", 4),
        adzuna_min_interval=_float("ADZUNA_MIN_INTERVAL_SECONDS", 0.6),
        http_timeout=_float("ADZUNA_TIMEOUT_SECONDS", 15.0),
        llm_timeout=_float("LLM_TIMEOUT_SECONDS", 120.0),
    )
