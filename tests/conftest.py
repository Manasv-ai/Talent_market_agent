"""Fakes for Gemini and Adzuna so the whole graph can be tested offline and deterministically."""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone

import pytest
from langchain_core.messages import AIMessage

from app import adzuna, llm
from app.llm import LLMFailure
from app.schemas import (
    BatchAnalysis, BriefDraft, ClarifyingQuestion, ExtraTitles, InsightDraft, PostingExtraction,
    RequestAssessment, SearchPlanOut,
)

NOW = datetime.now(timezone.utc)
SKILLS_IN_TEXT = ["SQL", "Python", "Power BI", "Postgres", "PostgreSQL", "Excel", "Tableau"]


def raw_job(i, title="Data Analyst", company=None, salary=True, age_days=3, text=None, predicted="0"):
    base = 800_000 + i * 10_000
    return {
        "id": 1000 + i, "title": f"<strong>{title}</strong>",
        "company": {"display_name": company or f"Company {i % 12} Ltd"},
        "location": {"display_name": f"Bengaluru, Karnataka ({i})"},
        "created": (NOW - timedelta(days=age_days + i % 20)).isoformat(),
        "description": text or f"Team {i}: we need <strong>SQL</strong> and Python; Power BI is a plus. " + ("Postgres" if i % 2 else "PostgreSQL"),
        "salary_min": base if salary else None, "salary_max": base + 200_000 if salary else None,
        "salary_is_predicted": predicted, "redirect_url": f"https://example.com/job/{i}",
        "category": {"label": "IT Jobs"},
    }


class FakeAdzuna:
    def __init__(self, pool, fail=False):
        self.pool, self.fail, self.calls = pool, fail, []

    async def search(self, country, page, params):
        self.calls.append((country, page, dict(params)))
        if self.fail:
            raise adzuna.AdzunaError("Adzuna rate limit reached", retryable=True, status=429)
        words = (params.get("title_only") or "").lower().split()
        max_days = params.get("max_days_old") or 10_000
        vis = []
        for r in self.pool:
            title = re.sub("<[^>]+>", "", r["title"]).lower()
            age = (NOW - datetime.fromisoformat(r["created"])).days
            if all(w in title for w in words) and age <= max_days:
                vis.append(r)
        return {"count": len(vis), "results": vis[(page - 1) * 50: page * 50]}


class FakeToolModel:
    """Behaves like a well-behaved Gemini: one search per title variant, next page while pages come back full."""

    async def ainvoke(self, messages):
        from langchain_core.messages import ToolMessage
        plan = json.loads(messages[1].content.split("Search plan:\n", 1)[1])
        calls_by_id, results = {}, {}
        for m in messages:
            if isinstance(m, AIMessage):
                for tc in m.tool_calls:
                    calls_by_id[tc["id"]] = tc
            if isinstance(m, ToolMessage):
                results[m.tool_call_id] = json.loads(m.content)

        def call(n, variant, page):
            return {"name": "search_jobs", "type": "tool_call", "id": f"c{n}",
                    "args": {"country": plan["country"], "title_keywords": variant, "location": plan["location"],
                             "max_days_old": plan["max_days_old"], "page": page}}

        if not calls_by_id:
            calls = [call(i, v, 1) for i, v in enumerate(plan["title_variants"][:2])]
        else:
            latest = {}
            for cid, tc in calls_by_id.items():
                v, pg = tc["args"]["title_keywords"], tc["args"]["page"]
                if v not in latest or pg > latest[v][0]:
                    latest[v] = (pg, results.get(cid, {}))
            calls = [call(len(calls_by_id) + i, v, pg + 1)
                     for i, (v, (pg, res)) in enumerate(latest.items()) if res.get("returned") == 50]
        return AIMessage(content="" if calls else "done", tool_calls=calls)


class FakeLLM:
    """Dispatches on the requested schema. Knobs let individual tests break specific steps."""

    def __init__(self):
        self.fail_batches: set[int] = set()
        self.bad_brief = False
        self.no_skills = False
        self.fail_tasks: set[str] = set()
        self.calls: list[str] = []

    async def structured_call(self, schema, messages, *, task, validate=None):
        self.calls.append(task)
        if task in self.fail_tasks:
            raise LLMFailure(f"{task}: forced failure")
        human = messages[-1].content
        if schema is RequestAssessment:
            out = self._assess(json.loads(human))
        elif schema is SearchPlanOut:
            r = json.loads(human)
            out = SearchPlanOut(title_variants=[r["role"], "Business Analyst"], exclude_keywords=["intern"],
                                max_days_old=60, distance_km=25, target_postings=100, rationale="test plan")
        elif schema is ExtraTitles:
            out = ExtraTitles(titles=["Reporting Analyst"])
        elif schema is BatchAnalysis:
            n_batch = int(task.rsplit("_", 1)[1])
            if n_batch in self.fail_batches:
                raise LLMFailure(f"{task}: forced failure")
            out = self._batch(human)
        elif schema is BriefDraft:
            out = self._brief(human)
        else:  # pragma: no cover
            raise AssertionError(schema)
        if validate:
            try:
                validate(out)
            except ValueError as exc:
                raise LLMFailure(f"{task}: validation failed ({exc})")
        return out, {"task": task, "model": "fake-primary", "attempts": 1, "fallback_used": False}

    # ---- behaviours
    def _assess(self, p):
        req, qa = p["request"], p["previous_questions_and_answers"]
        role, loc = req["role"], req["location"]
        loc_l = loc.lower()
        country = req.get("country") or ("in" if "bangalore" in loc_l or "bengaluru" in loc_l else "us" if "texas" in loc_l or "austin" in loc_l else "")
        vague = any(a["answer"].lower() in ("any", "not sure", "(no answer given)") for a in qa)
        if qa and not vague:
            role = next((a["answer"] for a in qa if "engineer" in a["answer"].lower()), role)
            loc = next((a["answer"] for a in qa if a["answer"].lower() == "austin"), loc)
        ambiguous_role = role.strip().lower() == "engineer"
        ambiguous_loc = loc_l == "texas" and not any(a["answer"].lower() == "austin" for a in qa) and not vague
        if (ambiguous_role or ambiguous_loc) and not p["final_round"] and not vague:
            qs = []
            if ambiguous_role:
                qs.append(ClarifyingQuestion(question="Which kind of engineer?", options=["Software Engineer", "Civil Engineer"]))
            if ambiguous_loc:
                qs.append(ClarifyingQuestion(question="Whole state or a city?", options=["Statewide", "Austin"]))
            return RequestAssessment(is_clear=False, role=role, location=loc, country_code=country, seniority="",
                                     work_mode="any", questions=qs, assumptions=[])
        assumptions = ["Interpreted vague answers as: whole state, software engineering."] if vague else []
        if ambiguous_role and vague:
            role = "Software Engineer"
        return RequestAssessment(is_clear=True, role=role, location=loc, country_code=country, seniority="",
                                 work_mode="any", questions=[], assumptions=assumptions)

    def _batch(self, human):
        items = []
        for m in re.finditer(r"\[(\d+)\] Title: (.*?) \| Company.*?\nText: (.*?)(?=\n\n\[|\Z)", human, re.S):
            idx, title, text = int(m.group(1)), m.group(2), m.group(3)
            rel = "analyst" in title.lower() and "data" in title.lower()
            skills = [] if self.no_skills else [s for s in SKILLS_IN_TEXT if s.lower() in text.lower()]
            items.append(PostingExtraction(idx=idx, relevant=rel, title="Data Analyst" if rel else "", skills=skills))
        return BatchAnalysis(items=items)

    def _brief(self, human):
        facts = json.loads(human.split("FACTS:\n", 1)[1])
        titles = json.loads(re.search(r"CANDIDATE_TITLES: (\[.*?\])\n", human).group(1))
        ins = [InsightDraft(fact_id=f["id"], text=f["statement"]) for f in facts[:5]]
        if self.bad_brief:
            ins[0] = InsightDraft(fact_id=facts[0]["id"], text="There are 98765 postings across the market.")
        return BriefDraft(summary=facts[0]["statement"], insights=ins, suggested_title=titles[0],
                          outlook="Competitive", outlook_reason="Many employers are hiring for the same profile.")


@pytest.fixture
def fake_llm(monkeypatch):
    f = FakeLLM()
    monkeypatch.setattr(llm, "structured_call", f.structured_call)
    monkeypatch.setattr(llm, "get_tool_model", lambda tools: FakeToolModel())
    return f


@pytest.fixture
def fake_adzuna(monkeypatch):
    holder = {}

    def install(pool, fail=False):
        client = FakeAdzuna(pool, fail=fail)
        monkeypatch.setattr(adzuna, "get_client", lambda: client)
        holder["client"] = client
        return client

    return install