"""Graph assembly.

                       ┌──────────────── answers ────────────────┐
                       ▼                                          │
START ─► assess_request ──(clear?)──► plan_search ─► [approve_plan] ─► fetch_postings ─(enough?)─► prepare_analysis
              │ no                         ▲                              ▲   │ too few            │ Send × N
              ▼                            │                              │   ▼                    ▼
           clarify  (interrupt)            │                              └─ broaden_search     analyse_batch ×N
                                                                                                    │
        finalize ◄──────────── write_brief ◄──────────────── merge_analysis ◄───────────────────────┘
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from . import nodes
from .state import AgentState


def build_graph(checkpointer):
    g = StateGraph(AgentState)
    g.add_node("assess_request", nodes.assess_request)
    g.add_node("clarify", nodes.clarify)
    g.add_node("plan_search", nodes.plan_search)
    g.add_node("approve_plan", nodes.approve_plan)
    g.add_node("fetch_postings", nodes.fetch_postings)
    g.add_node("broaden_search", nodes.broaden_search)
    g.add_node("prepare_analysis", nodes.prepare_analysis)
    g.add_node("analyse_batch", nodes.analyse_batch)
    g.add_node("merge_analysis", nodes.merge_analysis)
    g.add_node("write_brief", nodes.write_brief)
    g.add_node("finalize", nodes.finalize)

    g.add_edge(START, "assess_request")
    # DECISION #1: is the request clear?  no -> pause and ask, then re-assess with the answers
    g.add_conditional_edges("assess_request", nodes.route_after_assess,
                            {"clarify": "clarify", "plan_search": "plan_search", "finalize": "finalize"})
    g.add_edge("clarify", "assess_request")
    g.add_conditional_edges("plan_search", nodes.route_after_plan,
                            {"approve_plan": "approve_plan", "fetch_postings": "fetch_postings"})
    g.add_edge("approve_plan", "fetch_postings")
    # DECISION #2: enough postings?  no -> broaden and fetch again (bounded), else continue with what we have
    g.add_conditional_edges("fetch_postings", nodes.route_after_fetch,
                            {"broaden_search": "broaden_search", "prepare_analysis": "prepare_analysis", "finalize": "finalize"})
    g.add_edge("broaden_search", "fetch_postings")
    g.add_conditional_edges("prepare_analysis", nodes.fan_out_batches, ["analyse_batch"])   # map: Send per batch
    g.add_edge("analyse_batch", "merge_analysis")                                          # reduce
    g.add_conditional_edges("merge_analysis", nodes.route_after_merge,
                            {"write_brief": "write_brief", "finalize": "finalize"})
    g.add_edge("write_brief", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)
