"""Graph state: every field the agent reads or writes, with its reducer.

Design notes
------------
* Values are plain dicts / TypedDicts (JSON-friendly) instead of Pydantic instances, so the
  SQLite checkpointer can serialise them with no custom type registration and a paused run
  can be inspected or exported as-is.
* Fields marked ``Annotated[..., reducer]`` can be written by many nodes (or by many parallel
  ``Send`` branches). The reducer decides how writes merge instead of the last write winning.
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from .text_utils import fingerprint


# ----------------------------------------------------------------------------- value types
class HiringRequest(TypedDict, total=False):
    role: str
    location: str
    country: str          # optional ISO code chosen by the user, e.g. "in"
    seniority: str
    work_mode: str        # any | remote | onsite | hybrid
    currency: str
    notes: str


class ResolvedRequest(TypedDict):
    """The request after the assessment step normalised it."""
    role: str
    location: str
    country: str          # Adzuna country code (validated)
    seniority: str
    work_mode: str
    currency: str


class QA(TypedDict):
    question: str
    answer: str


class SearchPlan(TypedDict):
    role: str
    location: str
    country: str
    seniority: str
    work_mode: str
    title_variants: list[str]
    exclude_keywords: list[str]
    max_days_old: int
    distance_km: int          # 0 = API default
    target_postings: int
    rationale: str


class Posting(TypedDict):
    id: str
    title: str
    company: str
    location: str
    created: str | None
    description: str
    salary_min: float | None
    salary_max: float | None
    salary_is_predicted: bool
    contract_type: str | None
    contract_time: str | None
    category: str | None
    url: str | None


class QueryLogEntry(TypedDict, total=False):
    attempt: int
    title_keywords: str
    keywords: str
    location: str
    page: int
    returned: int
    total_matching: int
    error: str


class LLMCall(TypedDict):
    task: str
    model: str
    attempts: int
    fallback_used: bool


# ----------------------------------------------------------------------------- reducers
def merge_postings(left: list[Posting] | None, right: list[Posting] | None) -> list[Posting]:
    """Append new postings, dropping duplicates (same Adzuna id OR same title+company+city)."""
    merged = list(left or [])
    seen_ids = {p["id"] for p in merged}
    seen_fp = {fingerprint(p["title"], p["company"], p["location"], p.get("description", "")) for p in merged}
    for p in right or []:
        fp = fingerprint(p["title"], p["company"], p["location"], p.get("description", ""))
        if p["id"] in seen_ids or fp in seen_fp:
            continue
        seen_ids.add(p["id"])
        seen_fp.add(fp)
        merged.append(p)
    return merged


def add_unique(left: list[str] | None, right: list[str] | None) -> list[str]:
    out = list(left or [])
    for item in right or []:
        if item not in out:
            out.append(item)
    return out


# ----------------------------------------------------------------------------- main state
class AgentState(TypedDict, total=False):
    # input -----------------------------------------------------------------
    request: HiringRequest                       # what the user submitted
    require_plan_approval: bool                  # enables the second pause

    # clarification (pause #1) -------------------------------------------------
    resolved: ResolvedRequest                    # normalised request (set by assess_request)
    assessment: dict[str, Any]                   # latest clarity verdict + pending questions
    clarification_round: int                     # how many times we have paused to ask
    qa_log: Annotated[list[QA], operator.add]    # every question asked + the user's answer
    assumptions: Annotated[list[str], add_unique]

    # planning (+ optional pause #2) ---------------------------------------------
    plan: SearchPlan

    # fetching -------------------------------------------------------------------
    postings: Annotated[list[Posting], merge_postings]    # de-duplicated across attempts
    query_log: Annotated[list[QueryLogEntry], operator.add]
    fetch_attempt: int                                     # 0 = first fetch, then 1..N broadenings
    broadening_log: Annotated[list[str], operator.add]

    # analysis (parallel via Send) -----------------------------------------------
    batch_results: Annotated[list[dict[str, Any]], operator.add]
    batch_failures: Annotated[list[dict[str, Any]], operator.add]
    n_batches: int
    stats: dict[str, Any]                        # deterministic numbers (see analysis.py)
    analysed_postings: list[dict[str, Any]]      # per-posting table exposed by the API

    # output ---------------------------------------------------------------------
    brief: dict[str, Any]
    result: dict[str, Any]                       # final envelope returned to the caller
    status: str                                  # completed | insufficient_data | failed
    error: str

    # bookkeeping ------------------------------------------------------------------
    warnings: Annotated[list[str], add_unique]
    llm_calls: Annotated[list[LLMCall], operator.add]
