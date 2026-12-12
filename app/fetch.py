"""Fetch sub-graph: a small ReAct loop where Gemini decides which `search_jobs` calls to make.

    START -> agent --(tool calls?)--> tools --(target reached / budget spent?)--> END
               ^________________________|

* `agent` asks the tool-bound model what to do next, given the plan and what has been collected.
* `tools` executes the model's tool calls, merges + de-duplicates postings through a state reducer, and
  reports `unique_total` back to the model so it can decide when to stop.
* If the model never calls the tool (misbehaves), `run_fetch` falls back to a plain deterministic sweep
  so the run still gets data.
"""
from __future__ import annotations

import json
import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from . import llm
from .config import get_settings
from .prompts import FETCH_SYSTEM
from .state import Posting, QueryLogEntry, SearchPlan, merge_postings
from .tools import search_jobs


class FetchState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    plan: SearchPlan
    attempt: int
    postings: Annotated[list[Posting], merge_postings]
    query_log: Annotated[list[QueryLogEntry], operator.add]
    steps: int


async def agent(state: FetchState) -> dict[str, Any]:
    model = llm.get_tool_model([search_jobs])
    reply = await model.ainvoke(state["messages"])
    return {"messages": [reply], "steps": state.get("steps", 0) + 1}


async def tools(state: FetchState) -> dict[str, Any]:
    last: AIMessage = state["messages"][-1]
    new_postings: list[Posting] = []
    logs: list[QueryLogEntry] = []
    replies: list[ToolMessage] = []
    have = list(state.get("postings", []))
    for call in last.tool_calls:
        try:
            msg: ToolMessage = await search_jobs.ainvoke(call)   # ToolCall in -> ToolMessage (with artifact) out
            artifact = msg.artifact or {}
            got: list[Posting] = artifact.get("postings", [])
            entry = QueryLogEntry(attempt=state.get("attempt", 0), **artifact.get("log", {}))
            before = len(have)
            have = merge_postings(have, got)
            new_postings.extend(got)
            payload = json.loads(msg.content)
            payload["new_unique_postings"] = len(have) - before
            payload["unique_total"] = len(have)
            payload["target_postings"] = state["plan"]["target_postings"]
            content = json.dumps(payload)
        except Exception as exc:  # bad arguments from the model, etc. -> tell the model, don't crash
            content = json.dumps({"ok": False, "error": f"invalid tool call: {str(exc)[:200]}", "retryable": False})
            entry = QueryLogEntry(attempt=state.get("attempt", 0), error=str(exc)[:160], returned=0, total_matching=0)
        logs.append(entry)
        replies.append(ToolMessage(content=content, tool_call_id=call["id"], name=call["name"]))
    return {"messages": replies, "postings": new_postings, "query_log": logs}


def after_agent(state: FetchState) -> str:
    last = state["messages"][-1]
    wants_tools = isinstance(last, AIMessage) and bool(last.tool_calls)
    if wants_tools and state.get("steps", 0) <= get_settings().max_fetch_steps:
        return "tools"
    return END


def after_tools(state: FetchState) -> str:
    if len(state.get("postings", [])) >= state["plan"]["target_postings"]:
        return END
    if state.get("steps", 0) >= get_settings().max_fetch_steps:
        return END
    return "agent"


def build_fetch_graph():
    g = StateGraph(FetchState)
    g.add_node("agent", agent)
    g.add_node("tools", tools)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", after_agent, {"tools": "tools", END: END})
    g.add_conditional_edges("tools", after_tools, {"agent": "agent", END: END})
    return g.compile(checkpointer=False)   # sub-run is cheap to redo; keep it out of the SQLite checkpoints


_fetch_graph = None


def _graph():
    global _fetch_graph
    if _fetch_graph is None:
        _fetch_graph = build_fetch_graph()
    return _fetch_graph


def _opening_message(plan: SearchPlan, already: list[Posting], prior_queries: list[QueryLogEntry]) -> list:
    tried = [f"{q.get('title_keywords') or q.get('keywords')} (page {q.get('page')})" for q in prior_queries if not q.get("error")]
    brief = {
        "country": plan["country"],
        "location": plan["location"] if plan["work_mode"] != "remote" else "",
        "work_mode": plan["work_mode"],
        "title_variants": plan["title_variants"],
        "exclude_keywords": " ".join(plan["exclude_keywords"]),
        "distance_km": plan["distance_km"],
        "max_days_old": plan["max_days_old"],
        "target_postings": plan["target_postings"],
        "unique_postings_already_collected": len(already),
        "queries_already_run_do_not_repeat": tried[-20:],
    }
    return [SystemMessage(content=FETCH_SYSTEM), HumanMessage(content="Search plan:\n" + json.dumps(brief, indent=2))]


async def run_fetch(plan: SearchPlan, attempt: int, already: list[Posting], prior_queries: list[QueryLogEntry]):
    """Run the loop; returns (postings, query_log, warnings)."""
    warnings: list[str] = []
    final = await _graph().ainvoke(
        {
            "messages": _opening_message(plan, already, prior_queries),
            "plan": plan,
            "attempt": attempt,
            "postings": list(already),
            "query_log": [],
            "steps": 0,
        },
        {"recursion_limit": 60},
    )
    postings, logs = final.get("postings", []), final.get("query_log", [])
    if not logs:  # model never called the tool -> deterministic sweep so the run still has data
        warnings.append("The model did not call the jobs tool; ran a deterministic search instead.")
        postings, logs = list(already), []
        for variant in plan["title_variants"]:
            if len(postings) >= plan["target_postings"]:
                break
            call = {
                "name": "search_jobs", "type": "tool_call", "id": f"fallback-{len(logs)}",
                "args": {
                    "country": plan["country"], "title_keywords": variant,
                    "location": "" if plan["work_mode"] == "remote" else plan["location"],
                    "keywords": "remote" if plan["work_mode"] == "remote" else "",
                    "distance_km": plan["distance_km"], "max_days_old": plan["max_days_old"],
                    "exclude_keywords": " ".join(plan["exclude_keywords"]),
                },
            }
            try:
                msg = await search_jobs.ainvoke(call)
                art = msg.artifact or {}
                postings = merge_postings(postings, art.get("postings", []))
                logs.append(QueryLogEntry(attempt=attempt, **art.get("log", {})))
            except Exception as exc:  # noqa: BLE001
                logs.append(QueryLogEntry(attempt=attempt, error=str(exc)[:160], returned=0, total_matching=0))
    n_errors = sum(1 for q in logs if q.get("error"))
    if n_errors:
        warnings.append(f"{n_errors} of {len(logs)} search calls failed (rate limit, timeout or API error).")
    return postings, logs, warnings
