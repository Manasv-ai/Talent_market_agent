# Talent Market Scout: write-up

## Architecture
The agent is a LangGraph `StateGraph` over a typed `AgentState` (`app/state.py`). Nodes: `assess_request → clarify →
plan_search → [approve_plan] → fetch_postings ⇄ broaden_search → prepare_analysis → analyse_batch ×N → merge_analysis →
write_brief → finalize`. The two required decisions are conditional edges (`route_after_assess`, `route_after_fetch`), so
routing lives in the graph, not inside nodes.

The central choice is a **split of responsibilities**. Gemini does what it is good at: judging request clarity, planning
queries, deciding tool calls, and reading each posting (relevant? which skills?). Everything numeric (counts, medians,
quartiles, shares, recency, confidence tags) is computed in Python (`app/analysis.py`) from the postings. The brief's
prose is generated from a fixed table of facts, and any number in it that cannot be traced to those facts is rejected and
retried, then replaced by a template. This is what makes "every number traces back to postings" checkable, and it is
unit-tested. State holds plain dicts with reducers (`merge_postings` de-duplicates; `batch_results` and `warnings`
accumulate across parallel branches), which keeps SQLite checkpoints simple.

Fetching is a small sub-graph (agent ⇄ tools) so the **model decides the tool calls** (one per title variant, paging while pages
are full, stopping at the target) while code enforces a step budget and de-duplicates through the state reducer.
Analysis uses the `Send` API: one parallel branch per 50-posting batch, then a reduce step.

## Human-in-the-loop
Pause 1 is `interrupt()` inside `clarify`, reached only when `assess_request` finds the role or location ambiguous. The
checkpointer (SQLite, so it survives restarts) stores state keyed by `thread_id`; `Command(resume=answers)` re-enters
`clarify`, whose `interrupt()` now returns the answers, and the flow loops back to `assess_request` with them in state.
Vague answers are not re-asked; they become logged assumptions, and after two rounds the agent proceeds (or stops with a
clear message if the country is still unknown). Pause 2 (optional) shows the search plan for edits, validated before the run resumes.
The API runs the graph in a background task and the UI polls, so long runs never hit a proxy timeout.

## Failure modes (honest list)
- **Thin text.** Skills come from ~500-character snippets, so they are under-counted and biased towards what appears early in an ad. A deterministic keyword scan of ~120 known skills is unioned with Gemini's extraction to recover obvious misses, but it cannot see text the source never supplies, and it skips ambiguous words ("Go", "R") to protect precision.
- **Relevance is judged twice.** A token screen decides whether to broaden; the LLM decides final relevance. Unusual titles can fail the screen
  and trigger an unnecessary broadening, which widens the net with noisier postings.
- **Outlook is a heuristic.** Adzuna has demand data only; with no supply data the rating is reasoned from volume, employer spread and freshness, and capped at Medium confidence.
- **Pay heuristics.** Hourly detection (<500), the 8× outlier rule and excluding Adzuna-predicted pay can mis-handle odd data. They are reported in run notes, not hidden. No currency conversion.
- **Duplicates.** De-duplication (id, or title+employer+city+opening text) catches re-posts but not paraphrased copies, and could merge two openings with identical text.
- **Not tested live.** Tests use fake Gemini/Adzuna backends. Real-model behaviour (tool-call quality, schema adherence, Adzuna parameter semantics) still needs a shake-down run; the retry/fallback ladder is there for exactly that.
- **Scale.** Single-process state (run tracking, rate limits) and free-tier Adzuna/Gemini quotas bound concurrency.

## What next
Store per-run results for comparison over time; add a second data source and cross-source de-duplication; fetch full ad text
where terms allow; add FX conversion with a dated rate; evaluate outlook labels against recruiter judgement; a LangGraph
`Store` for remembering a user's preferred currency and country; live evals on a fixed set of roles; and streaming progress (SSE) instead of polling.