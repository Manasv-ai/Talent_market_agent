"""The jobs API exposed as a LangChain tool, bound to Gemini in the fetch loop."""
from __future__ import annotations

import json
from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator, model_validator

from . import adzuna
from .countries import SUPPORTED_COUNTRIES


class SearchJobsArgs(BaseModel):
    """Arguments the model fills in. Unset numeric values are 0, unset text values are ''."""

    country: str = Field(description="Adzuna country code, e.g. 'in', 'us', 'gb'.")
    title_keywords: str = Field("", description="Words that must appear in the JOB TITLE, e.g. 'data analyst'. Best for precision.")
    keywords: str = Field("", description="Words that must appear anywhere in the posting.")
    keywords_any: str = Field("", description="Postings matching ANY of these words are returned.")
    exclude_keywords: str = Field("", description="Words that must NOT appear, e.g. 'intern trainee'.")
    location: str = Field("", description="City, state or region, e.g. 'Bengaluru'. Empty = whole country.")
    distance_km: int = Field(0, ge=0, le=200, description="Radius around location in km; 0 = default.")
    max_days_old: int = Field(0, ge=0, le=365, description="Only postings newer than this many days; 0 = no limit.")
    page: int = Field(1, ge=1, le=10, description="Result page, 50 postings per page. Start at 1.")
    sort_by: Literal["relevance", "date"] = "relevance"

    @field_validator("country")
    @classmethod
    def _country_ok(cls, v: str) -> str:
        v = v.strip().lower()
        if v not in SUPPORTED_COUNTRIES:
            raise ValueError(f"unsupported country '{v}'. Use one of: {', '.join(sorted(SUPPORTED_COUNTRIES))}")
        return v

    @model_validator(mode="after")
    def _needs_a_query(self):
        if not (self.title_keywords or self.keywords or self.keywords_any):
            raise ValueError("provide at least one of title_keywords, keywords or keywords_any")
        return self


@tool(args_schema=SearchJobsArgs, response_format="content_and_artifact")
async def search_jobs(
    country: str,
    title_keywords: str = "",
    keywords: str = "",
    keywords_any: str = "",
    exclude_keywords: str = "",
    location: str = "",
    distance_km: int = 0,
    max_days_old: int = 0,
    page: int = 1,
    sort_by: str = "relevance",
) -> tuple[str, dict]:
    """Search live job postings on Adzuna. Returns up to 50 postings per page plus the total number of
    matching postings. Call it once per job-title variant, then request further pages (page=2, 3, ...)
    until enough postings are collected. Never repeat an identical call."""
    params = {
        "title_only": title_keywords,
        "what_and": keywords,
        "what_or": keywords_any,
        "what_exclude": exclude_keywords,
        "where": location,
        "distance": distance_km,
        "max_days_old": max_days_old,
        "sort_by": sort_by,
    }
    log = {
        "title_keywords": title_keywords,
        "keywords": keywords,
        "location": location,
        "page": page,
    }
    try:
        data = await adzuna.get_client().search(country, page, params)
    except adzuna.AdzunaError as exc:
        content = json.dumps({"ok": False, "error": str(exc), "retryable": exc.retryable})
        return content, {"postings": [], "log": {**log, "returned": 0, "total_matching": 0, "error": str(exc)}}

    results = data.get("results") or []
    postings = [adzuna.to_posting(r, country) for r in results if r.get("id") is not None]
    total = int(data.get("count") or 0)
    with_pay = sum(1 for p in postings if p["salary_min"] and not p["salary_is_predicted"])
    content = json.dumps(
        {
            "ok": True,
            "page": page,
            "returned": len(postings),
            "total_matching": total,
            "pay_listed_pct": round(100 * with_pay / len(postings)) if postings else 0,
            "sample_titles": [p["title"] for p in postings[:4]],
            "note": "No more pages." if len(postings) < 50 else "More pages likely available.",
        }
    )
    return content, {"postings": postings, "log": {**log, "returned": len(postings), "total_matching": total}}
