"""Graph nodes and routing functions.

Convention: nodes return *partial state updates*; routers (used by conditional edges) only read state.
Anything that can fail for external reasons (LLM, jobs API) degrades gracefully instead of raising.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Send, interrupt
from pydantic import ValidationError

from . import analysis, llm
from .config import get_settings
from .countries import countries_for_prompt, country_currency, is_supported
from .fetch import run_fetch
from .llm import LLMFailure
from .prompts import ASSESS_SYSTEM, BATCH_SYSTEM, BRIEF_SYSTEM, BROADEN_SYSTEM, PLAN_SYSTEM
from .skill_scan import scan_skills
from .schemas import (
    BatchAnalysis, BriefDraft, ExtraTitles, MarketBrief, PlanEdit, RequestAssessment, SearchPlanOut,
)
from .state import AgentState, ResolvedRequest, SearchPlan
from .text_utils import strip_seniority, title_matches

TOP_COUNTRY_OPTIONS = ["India", "United States", "United Kingdom", "Canada"]


def _call_meta(meta: dict) -> list[dict]:
    return [{k: meta[k] for k in ("task", "model", "attempts", "fallback_used")}]


# =============================================================================== 1. intake / clarify
def finalize_assessment(a: RequestAssessment, req: dict, final_round: bool) -> tuple[dict, ResolvedRequest, list[str]]:
    """Pure post-processing of the model's verdict: enforce hard rules the model must not decide alone."""
    country = (req.get("country") or a.country_code or "").strip().lower()
    if not is_supported(country):
        country = ""
    questions = [q.model_dump() for q in a.questions][:3]
    is_clear = a.is_clear

    if not country:
        is_clear = False
        if not any("country" in q["question"].lower() for q in questions):
            questions = ([{"question": "Which country is this location in?", "options": TOP_COUNTRY_OPTIONS}] + questions)[:3]
    elif not is_clear and not questions:
        is_clear = True          # nothing concrete to ask -> proceed
    if final_round and country:
        is_clear, questions = True, []
    if is_clear:
        questions = []

    user_mode = req.get("work_mode", "any")
    resolved = ResolvedRequest(
        role=a.role.strip() or req["role"],
        location=a.location.strip() or req["location"],
        country=country,
        seniority=(req.get("seniority") or a.seniority or "").strip(),
        work_mode=user_mode if user_mode != "any" else a.work_mode,
        currency=(req.get("currency") or country_currency(country)).upper(),
    )
    assumptions = [x.strip() for x in a.assumptions if x.strip()] if is_clear else []
    if is_clear and req.get("currency") and country and req["currency"].upper() != country_currency(country):
        assumptions.append(
            f"Salaries are reported in {country_currency(country)} (the local currency of the postings); "
            f"no conversion to {req['currency'].upper()} was performed."
        )
    return {"is_clear": is_clear, "questions": questions}, resolved, assumptions


async def assess_request(state: AgentState) -> dict[str, Any]:
    s = get_settings()
    rnd = state.get("clarification_round", 0)
    final_round = rnd >= s.max_clarify_rounds
    payload = {"request": state["request"], "previous_questions_and_answers": state.get("qa_log", []), "final_round": final_round}
    messages = [SystemMessage(content=ASSESS_SYSTEM.format(countries=countries_for_prompt())),
                HumanMessage(content=json.dumps(payload))]
    try:
        verdict, meta = await llm.structured_call(RequestAssessment, messages, task="assess_request")
    except LLMFailure as exc:
        busy = llm.is_transient(str(exc))
        return {"error": ("The AI model is rate-limited or busy right now (likely the free-tier per-minute quota). "
                          "Wait about a minute and try again." if busy else
                          "The request could not be analysed right now. Please try again in a moment."),
                "warnings": [str(exc)]}
    assessment, resolved, assumptions = finalize_assessment(verdict, state["request"], final_round)
    update: dict[str, Any] = {"assessment": assessment, "resolved": resolved,
                              "assumptions": assumptions, "llm_calls": _call_meta(meta)}
    if not resolved["country"] and final_round:
        update["error"] = ("Could not determine which country the location is in, so no search was run. "
                           "Please include a country (supported: " + countries_for_prompt() + ").")
    return update


async def clarify(state: AgentState) -> dict[str, Any]:
    """PAUSE #1. interrupt() stops the graph and surfaces the questions; the value passed to
    Command(resume=...) becomes interrupt()'s return value. The node restarts from its first line on
    resume, which is safe because nothing before interrupt() has side effects."""
    questions = state["assessment"]["questions"]
    rnd = state.get("clarification_round", 0)
    answers = interrupt({"kind": "clarify", "round": rnd + 1, "questions": questions})
    if not isinstance(answers, list):
        answers = [answers]
    qa = []
    for i, q in enumerate(questions):
        raw = answers[i] if i < len(answers) else ""
        if isinstance(raw, dict):
            raw = raw.get("answer", "")
        text = str(raw).strip() or "(no answer given)"
        qa.append({"question": q["question"], "answer": text[:300]})
    return {"qa_log": qa, "clarification_round": rnd + 1}


def route_after_assess(state: AgentState) -> str:
    if state.get("error"):
        return "finalize"
    return "plan_search" if state["assessment"]["is_clear"] else "clarify"


# =============================================================================== 2. plan (+ pause #2)
def build_plan(r: ResolvedRequest, out: SearchPlanOut | None) -> SearchPlan:
    s = get_settings()
    role_variant = f"{r['seniority']} {r['role']}".strip()
    raw = list(out.title_variants) if out else []
    variants: list[str] = []
    for v in [role_variant, *raw]:
        v = " ".join(v.split())
        if v and v.lower() not in [x.lower() for x in variants]:
            variants.append(v)
    target = out.target_postings if out and out.target_postings > 0 else s.default_target_postings
    return SearchPlan(
        role=r["role"], location=r["location"], country=r["country"], seniority=r["seniority"],
        work_mode=r["work_mode"], title_variants=variants[:5],
        exclude_keywords=[w.strip() for w in (out.exclude_keywords if out else []) if w.strip()][:5],
        max_days_old=min(max(out.max_days_old if out else 60, 7), 365),
        distance_km=min(max(out.distance_km if out else 0, 0), 200),
        target_postings=min(max(target, 20), s.max_target_postings),
        rationale=(out.rationale if out else "Default plan (the planner model was unavailable)."),
    )


async def plan_search(state: AgentState) -> dict[str, Any]:
    r = state["resolved"]
    messages = [SystemMessage(content=PLAN_SYSTEM), HumanMessage(content=json.dumps(r))]
    try:
        out, meta = await llm.structured_call(SearchPlanOut, messages, task="plan_search")
        return {"plan": build_plan(r, out), "llm_calls": _call_meta(meta)}
    except LLMFailure as exc:
        return {"plan": build_plan(r, None), "warnings": [f"Used a default search plan: {exc}"]}


def route_after_plan(state: AgentState) -> str:
    return "approve_plan" if state.get("require_plan_approval") else "fetch_postings"


async def approve_plan(state: AgentState) -> dict[str, Any]:
    """PAUSE #2 (optional). Resume value: {"approve": true} or {"plan": {...edits}}."""
    decision = interrupt({"kind": "approve_plan", "plan": state["plan"]})
    plan = dict(state["plan"])
    update: dict[str, Any] = {}
    edits_raw = decision.get("plan") if isinstance(decision, dict) else None
    if edits_raw:
        try:
            edits = PlanEdit(**edits_raw).model_dump(exclude_none=True)
        except ValidationError:
            return {"warnings": ["The submitted plan edits were invalid and were ignored."]}
        s = get_settings()
        if "title_variants" in edits:
            edits["title_variants"] = [v.strip() for v in edits["title_variants"] if v.strip()][:6] or plan["title_variants"]
        if "target_postings" in edits:
            edits["target_postings"] = min(edits["target_postings"], s.max_target_postings)
        plan.update(edits)
        update["assumptions"] = ["User edited the search plan before fetching: " + ", ".join(sorted(edits)) + "."]
    update["plan"] = plan
    return update


# =============================================================================== 3. fetch + decide
async def fetch_postings(state: AgentState) -> dict[str, Any]:
    attempt = state.get("fetch_attempt", 0)
    postings, logs, warns = await run_fetch(state["plan"], attempt, state.get("postings", []), state.get("query_log", []))
    update: dict[str, Any] = {"postings": postings, "query_log": logs, "warnings": warns}
    if logs and all(q.get("error") for q in logs) and not postings:
        update["error"] = ("The jobs data source is unavailable right now (all search calls failed). "
                           "Please try again in a few minutes.")
    return update


def route_after_fetch(state: AgentState) -> str:
    """DECISION #2: enough postings? If not, broaden and fetch again (at most MAX_BROADEN_RETRIES times)."""
    s = get_settings()
    if state.get("error"):
        return "finalize"
    plan, postings = state["plan"], state.get("postings", [])
    screened = sum(title_matches(p["title"], plan["title_variants"]) for p in postings)
    if screened < s.min_postings and state.get("fetch_attempt", 0) < s.max_broaden_retries:
        return "broaden_search"
    return "prepare_analysis" if postings else "finalize"


async def broaden_search(state: AgentState) -> dict[str, Any]:
    attempt = state.get("fetch_attempt", 0) + 1
    plan = dict(state["plan"])
    notes: list[str] = []

    new_days = min(plan["max_days_old"] * (3 if attempt == 1 else 2), 180)
    if new_days != plan["max_days_old"]:
        notes.append(f"widened the date window from {plan['max_days_old']} to {new_days} days")
        plan["max_days_old"] = new_days
    stripped = [strip_seniority(v) for v in plan["title_variants"]]
    merged = list(plan["title_variants"])
    for v in stripped:
        if v and v.lower() not in [m.lower() for m in merged]:
            merged.append(v)
    if len(merged) > len(plan["title_variants"]):
        notes.append("also searched titles without seniority words")
    if plan["distance_km"] > 0:
        new_r = 50 if attempt == 1 else 100
        if new_r > plan["distance_km"]:
            notes.append(f"widened the search radius to {new_r} km")
            plan["distance_km"] = new_r
    if attempt == 2 and plan["exclude_keywords"]:
        notes.append("removed exclusion keywords")
        plan["exclude_keywords"] = []
    warn: list[str] = []
    try:
        extra, _meta = await llm.structured_call(
            ExtraTitles,
            [SystemMessage(content=BROADEN_SYSTEM),
             HumanMessage(content=json.dumps({"role": plan["role"], "already_tried": merged}))],
            task="broaden_titles",
        )
        added = [t for t in extra.titles if t.strip() and t.lower() not in [m.lower() for m in merged]][:4]
        if added:
            merged.extend(added)
            notes.append("added related titles: " + ", ".join(added))
    except LLMFailure:
        warn.append("Could not generate related job titles while broadening; used rule-based broadening only.")
    plan["title_variants"] = merged[:8]
    msg = f"Retry {attempt}: only a few matching postings were found, so the search was broadened ({'; '.join(notes) or 'no further widening possible'})."
    return {"plan": plan, "fetch_attempt": attempt, "broadening_log": [msg], "warnings": warn}


# =============================================================================== 4. analyse in parallel
async def prepare_analysis(state: AgentState) -> dict[str, Any]:
    size = get_settings().analysis_batch_size
    return {"n_batches": math.ceil(len(state["postings"]) / size)}


def fan_out_batches(state: AgentState) -> list[Send]:
    """Map step: one Send per batch -> analyse_batch runs once per batch, in parallel."""
    size = get_settings().analysis_batch_size
    postings, r = state["postings"], state["resolved"]
    return [
        Send("analyse_batch", {"batch_index": i, "role": r["role"], "location": r["location"],
                               "postings": postings[i * size:(i + 1) * size]})
        for i in range(math.ceil(len(postings) / size))
    ]


def _batch_prompt(batch: list[dict]) -> str:
    lines = []
    for i, p in enumerate(batch):
        lines.append(f"[{i}] Title: {p['title']} | Company: {p['company']} | Location: {p['location']}\n"
                     f"Text: {p['description'][:600]}")
    return "\n\n".join(lines)


async def analyse_batch(payload: dict[str, Any]) -> dict[str, Any]:
    batch, i = payload["postings"], payload["batch_index"]
    n = len(batch)

    def check_coverage(a: BatchAnalysis) -> None:
        got = {it.idx for it in a.items if 0 <= it.idx < n}
        if len(got) < max(1, int(0.8 * n)):
            raise ValueError(f"returned items for only {len(got)} of {n} postings; return one item for every idx 0..{n - 1}")

    messages = [SystemMessage(content=BATCH_SYSTEM.format(role=payload["role"], location=payload["location"])),
                HumanMessage(content=_batch_prompt(batch))]
    try:
        out, meta = await llm.structured_call(BatchAnalysis, messages, task=f"analyse_batch_{i + 1}", validate=check_coverage)
    except LLMFailure as exc:
        return {"batch_failures": [{"batch": i, "posting_ids": [p["id"] for p in batch], "error": str(exc)[:200]}],
                "warnings": [f"Analysis batch {i + 1} failed; its {n} postings are excluded from the statistics."]}
    items, seen = [], set()
    for it in out.items:
        if not (0 <= it.idx < n) or it.idx in seen:
            continue
        seen.add(it.idx)
        skills = [s.strip() for s in it.skills if s and s.strip()][:25]
        items.append({"posting_id": batch[it.idx]["id"], "relevant": it.relevant,
                      "title": it.title.strip() if it.relevant else "", "skills": skills if it.relevant else []})
    return {"batch_results": [{"batch": i, "items": items}], "llm_calls": _call_meta(meta)}


async def merge_analysis(state: AgentState) -> dict[str, Any]:
    """Reduce step: merge every batch, then compute ALL numbers deterministically."""
    extractions: dict[str, dict] = {}
    for br in state.get("batch_results", []):
        for it in br["items"]:
            extractions.setdefault(it["posting_id"], it)
    failed_n = sum(len(f["posting_ids"]) for f in state.get("batch_failures", []))
    # Recall booster: union the model's skills with a literal keyword scan of the posting's own text.
    by_id = {p["id"]: p for p in state["postings"]}
    scan_added = 0
    for pid, e in list(extractions.items()):
        if not e["relevant"] or pid not in by_id:
            continue
        p = by_id[pid]
        scanned = scan_skills(f"{p['title']}. {p['description']}")
        known = {analysis.skill_key(s) for s in e["skills"]}
        extra = [s for s in scanned if analysis.skill_key(s) not in known]
        scan_added += len(extra)
        extractions[pid] = {**e, "skills_scan": scanned, "skills": list(e["skills"]) + extra}
    currency = state["resolved"]["currency"]
    stats = analysis.compute_stats(state["postings"], extractions, state.get("query_log", []),
                                   state["plan"], country_currency(state["resolved"]["country"]) or currency,
                                   failed_batch_postings=failed_n)
    stats["quality"]["skill_mentions_added_by_scan"] = scan_added
    table = []
    for p in state["postings"]:
        e = extractions.get(p["id"])
        annual, status = analysis.posting_salary(p)
        table.append({"id": p["id"], "title": p["title"], "company": p["company"], "location": p["location"],
                      "created": p["created"], "url": p["url"],
                      "relevant": None if e is None else e["relevant"],
                      "normalised_title": (e or {}).get("title", ""), "skills": (e or {}).get("skills", []),
                      "skills_from_scan": (e or {}).get("skills_scan", []),
                      "salary_annual": annual, "salary_status": status})
    return {"stats": stats, "analysed_postings": table}


def route_after_merge(state: AgentState) -> str:
    return "write_brief" if state["stats"]["demand"]["relevant"] > 0 else "finalize"


# =============================================================================== 5. brief
def _check_draft(draft: BriefDraft, facts: list[dict], titles: list[str]) -> None:
    by_id = {f["id"]: f for f in facts}
    all_allowed = analysis.allowed_numbers(facts)
    problems = []
    if draft.suggested_title.strip().lower() not in [t.lower() for t in titles]:
        problems.append(f"suggested_title must be exactly one of {titles}")
    for label, text in (("summary", draft.summary), ("outlook_reason", draft.outlook_reason)):
        bad = analysis.unsupported_numbers(text, all_allowed)
        if bad:
            problems.append(f"{label} contains numbers not in FACTS: {bad}")
    valid = 0
    for ins in draft.insights:
        f = by_id.get(ins.fact_id)
        if not f:
            problems.append(f"unknown fact_id '{ins.fact_id}'")
            continue
        valid += 1
        bad = analysis.unsupported_numbers(ins.text, analysis.allowed_numbers([f]))
        if bad:
            problems.append(f"insight for {ins.fact_id} contains numbers not in that fact: {bad}")
    if valid == 0:
        problems.append("no insight referenced a valid fact_id")
    if problems:
        raise ValueError("; ".join(problems))


def _fallback_draft(facts: list[dict], titles: list[str], r: dict) -> BriefDraft:
    by_id = {f["id"]: f for f in facts}
    summary = " ".join(by_id[k]["statement"] for k in ("demand_volume", "pay_range") if k in by_id)
    return BriefDraft(
        summary=summary, insights=[{"fact_id": f["id"], "text": f["statement"]} for f in facts],
        suggested_title=titles[0], outlook="Competitive",
        outlook_reason="Not rated: the model could not produce a validated assessment, so this is a neutral default.",
    )


async def write_brief(state: AgentState) -> dict[str, Any]:
    stats, r = state["stats"], state["resolved"]
    facts = analysis.build_facts(stats)
    titles = [t["title"] for t in stats["titles"]["top"]] or [r["role"]]
    d, e = stats["demand"], stats["employers"]
    signals = {"relevant_postings": d["relevant"], "distinct_employers": d["distinct_employers"],
               "top5_employer_share_pct": e["top5_share_pct"], "pct_posted_last_7d": d.get("pct_last_7d"),
               "pct_posted_last_30d": d.get("pct_last_30d"), "pay_disclosure_pct": stats["compensation"]["disclosure_pct"],
               "api_reported_matches": d["api_reported_matches_largest_query"],
               "distinct_skills_requested": stats["skills"]["distinct"]}
    human = (f"Role: {r['role']}\nLocation: {r['location']} ({r['country']})\n"
             f"CANDIDATE_TITLES: {json.dumps(titles)}\nOUTLOOK_SIGNALS: {json.dumps(signals)}\n"
             f"FACTS:\n{json.dumps([{k: f[k] for k in ('id', 'category', 'statement')} for f in facts], indent=1)}")
    warn: list[str] = []
    llm_calls: list[dict] = []
    fallback = False
    try:
        draft, meta = await llm.structured_call(
            BriefDraft, [SystemMessage(content=BRIEF_SYSTEM), HumanMessage(content=human)],
            task="write_brief", validate=lambda dr: _check_draft(dr, facts, titles))
        llm_calls = _call_meta(meta)
    except LLMFailure as exc:
        draft, fallback = _fallback_draft(facts, titles, r), True
        warn.append(f"The brief was assembled from templates because the model output failed validation ({str(exc)[:160]}).")

    by_fact = {f["id"]: f for f in facts}
    by_post = {p["id"]: p for p in state["postings"]}
    capped = bool(stats["quality"]["capped_at_medium"])

    def make(fact: dict, text: str) -> dict:
        ev = [{"id": i, "title": by_post[i]["title"], "company": by_post[i]["company"], "url": by_post[i]["url"]}
              for i in fact["evidence_ids"][:3] if i in by_post]
        # skills are read from short ad snippets, so a skill share is a lower bound: never rate it High
        cap = capped or (fact["kind"] == "skill" and bool(stats["quality"]["snippet_limited"]))
        return {"id": fact["id"], "category": fact["category"], "text": text,
                "confidence": analysis.confidence_for(fact, cap), "postings_count": fact["count"],
                "postings_base": fact["base"], "evidence": ev}

    insights, used = [], set()
    for ins in draft.insights:
        f = by_fact.get(ins.fact_id)
        if f and f["id"] not in used:
            used.add(f["id"])
            insights.append(make(f, ins.text.strip()))
    for f in facts:                      # volume and pay are what a client asks first: always include them
        if f["id"] in ("demand_volume", "pay_range") and f["id"] not in used:
            used.add(f["id"])
            insights.append(make(f, f["statement"]))
    for f in facts:                      # and always show at least 4 findings
        if len(insights) >= 4:
            break
        if f["id"] not in used:
            used.add(f["id"])
            insights.append(make(f, f["statement"]))
    order = {f["id"]: n for n, f in enumerate(facts)}
    insights.sort(key=lambda i: order[i["id"]])      # stable reading order: volume, recency, employers, pay, skills

    c = stats["compensation"]
    band = ({"currency": c["currency"], "low": c["p25"], "median": c["median"], "high": c["p75"],
             "based_on_postings": c["postings_disclosing"],
             "confidence": analysis.confidence_for(by_fact["pay_range"], capped)} if c.get("median") else None)
    title = next((t for t in titles if t.lower() == draft.suggested_title.strip().lower()), titles[0])
    base_conf = "Low" if d["relevant"] < 10 or fallback else "Medium"   # never High: no candidate-supply data
    hidden = {"posting_ids", "relevant_posting_ids", "pay_posting_ids"}
    clean = lambda obj: ({k: clean(v) for k, v in obj.items() if k not in hidden} if isinstance(obj, dict)  # noqa: E731
                         else [clean(x) for x in obj] if isinstance(obj, list) else obj)
    brief = {
        "summary": draft.summary.strip(),
        "insights": insights,
        "recommendations": {"suggested_title": title, "salary_band": band,
                            "top_skills": [{"skill": s["skill"], "postings_count": s["postings"], "share_pct": s["share_pct"]}
                                           for s in stats["skills"]["top"][:8]]},
        "hiring_outlook": {"rating": draft.outlook, "reason": draft.outlook_reason.strip(), "confidence": base_conf},
        "market_data": clean({k: stats[k] for k in ("demand", "employers", "compensation", "skills", "titles")}),
    }
    return {"brief": brief, "llm_calls": llm_calls, "warnings": warn}


# =============================================================================== 6. finalize
def build_run_notes(state: AgentState) -> dict[str, Any]:
    s = get_settings()
    stats = state.get("stats") or {}
    d = stats.get("demand", {})
    comp = stats.get("compensation", {})
    calls = state.get("llm_calls", [])
    salary_notes = []
    if comp:
        salary_notes.append(f"Salaries are annual, in {comp['currency']}; only employer-advertised pay is used.")
        if comp["predicted_excluded"]:
            salary_notes.append(f"{comp['predicted_excluded']} Adzuna-predicted salaries were excluded.")
        if comp["converted_from_hourly"]:
            salary_notes.append(f"{comp['converted_from_hourly']} hourly rates were converted to annual (x{analysis.HOURS_PER_YEAR} hours).")
        if comp["outliers_excluded"]:
            salary_notes.append(f"{comp['outliers_excluded']} implausible salary values were excluded as outliers.")
    assumptions = list(state.get("assumptions", []))
    if stats and stats["quality"]["snippet_limited"]:
        added = stats["quality"].get("skill_mentions_added_by_scan", 0)
        assumptions.append(
            "Skills combine the model's reading of each ad with a keyword scan of well-known skills "
            f"(the scan added {added} skill mentions the model had not listed). Shares are still lower bounds: "
            f"the jobs source supplies only about {stats['quality']['avg_description_chars']} characters of each ad, "
            "so skills mentioned later in the ad are not seen.")
    searches = [{k: v for k, v in q.items() if v not in ("", None)} for q in state.get("query_log", [])]
    return {
        "questions_asked": state.get("qa_log", []),
        "assumptions": assumptions,
        "searches": searches,
        "postings_fetched_unique": len(state.get("postings", [])),
        "postings_analysed_relevant": d.get("relevant", 0),
        "postings_excluded_irrelevant": d.get("irrelevant", 0),
        "postings_unclassified": d.get("unclassified", 0),
        "search_attempts": state.get("fetch_attempt", 0) + 1 if state.get("plan") else 0,
        "broadening_steps": state.get("broadening_log", []),
        "analysis_batches": {"total": state.get("n_batches", 0), "succeeded": len(state.get("batch_results", [])),
                             "failed": len(state.get("batch_failures", []))},
        "salary_notes": salary_notes,
        "warnings": state.get("warnings", []),
        "models": {"primary": s.primary_model, "fallback": s.fallback_model,
                   "llm_calls": len(calls), "fallback_used_in_calls": sum(1 for c in calls if c["fallback_used"]),
                   "calls": calls},
    }


async def finalize(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    notes = build_run_notes(state)
    thread_id = (config.get("configurable") or {}).get("thread_id", "")
    if state.get("error"):
        return {"status": "failed", "result": {"status": "failed", "message": state["error"], "brief": None, "run_notes": notes}}
    if not state.get("brief"):
        fetched = len(state.get("postings", []))
        msg = ("No postings were found for this search, even after broadening it." if fetched == 0 else
               f"{fetched} postings were found but none were relevant to the requested role, so no brief was written.")
        return {"status": "insufficient_data", "result": {"status": "insufficient_data", "message": msg, "brief": None, "run_notes": notes}}
    r = state["resolved"]
    brief = {
        "meta": {"thread_id": thread_id, "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "data_source": "Adzuna job postings (advertised pay only)", "country": r["country"],
                 "currency": state["stats"]["currency"], "salary_period": "annual"},
        "request": {"role": r["role"], "location": r["location"], "seniority": r["seniority"], "work_mode": r["work_mode"],
                    "submitted": state["request"]},
        **state["brief"],
        "run_notes": notes,
    }
    try:
        validated = MarketBrief.model_validate(brief).model_dump()
    except ValidationError as exc:
        return {"status": "failed", "result": {"status": "failed", "message": f"Internal error assembling the brief: {str(exc)[:300]}",
                                               "brief": None, "run_notes": notes}}
    return {"status": "completed", "result": {"status": "completed", "message": "", "brief": validated, "run_notes": notes}}