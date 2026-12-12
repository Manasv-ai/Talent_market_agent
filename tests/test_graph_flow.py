"""End-to-end graph behaviour with fake Gemini + Adzuna."""
from __future__ import annotations

import statistics

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from app.graph import build_graph
from tests.conftest import raw_job


def cfg(tid):
    return {"configurable": {"thread_id": tid}, "max_concurrency": 4}


def pool_120():
    # 100 relevant 'Data Analyst' postings (50 disclose pay) + 20 unrelated ones
    rel = [raw_job(i, salary=(i % 2 == 0)) for i in range(100)]
    junk = [raw_job(200 + i, title="Data Analyst Trainer Sales Executive" if False else "Warehouse Operative") for i in range(20)]
    return rel + junk


def interrupted(out):
    return out.get("__interrupt__")


async def test_clear_request_runs_straight_through(fake_llm, fake_adzuna):
    fake_adzuna(pool_120())
    graph = build_graph(MemorySaver())
    out = await graph.ainvoke({"request": {"role": "Data Analyst", "location": "Bangalore"}}, cfg("t1"))
    assert not interrupted(out)
    res = out["result"]
    assert res["status"] == "completed"
    brief = res["brief"]
    notes = brief["run_notes"]
    assert notes["questions_asked"] == []
    assert "assess_request" in fake_llm.calls and fake_llm.calls.count("assess_request") == 1

    # every number is traceable: relevant count == number of Data Analyst postings in the pool
    assert notes["postings_analysed_relevant"] == 100
    # salary: median over the 50 postings that disclose pay (midpoint of min/max)
    mids = [((800_000 + i * 10_000) + (800_000 + i * 10_000 + 200_000)) / 2 for i in range(100) if i % 2 == 0]
    comp = brief["market_data"]["compensation"]
    assert comp["postings_disclosing"] == 50
    assert comp["median"] == round(statistics.median(mids))
    assert comp["disclosure_pct"] == 50.0
    # skills counted once per posting, Postgres/PostgreSQL merged into one entry
    skills = {s["skill"]: s["postings_count"] for s in brief["recommendations"]["top_skills"]}
    assert skills["PostgreSQL"] == 100 and skills["SQL"] == 100
    assert "Postgres" not in skills
    # every insight has confidence + count; target is 100 postings -> 2 batches of 50
    assert all(i["confidence"] in ("High", "Medium", "Low") and i["postings_count"] >= 0 for i in brief["insights"])
    assert notes["analysis_batches"] == {"total": 2, "succeeded": 2, "failed": 0}
    assert brief["hiring_outlook"]["rating"] in ("Favourable", "Competitive", "Hard to fill")
    assert brief["hiring_outlook"]["confidence"] != "High"


async def test_ambiguous_request_pauses_then_resumes_with_answers(fake_llm, fake_adzuna):
    fake_adzuna([raw_job(i, title="Software Engineer Data Analyst") for i in range(60)])
    graph = build_graph(MemorySaver())
    c = cfg("t2")
    out = await graph.ainvoke({"request": {"role": "Engineer", "location": "Texas"}}, c)
    intr = interrupted(out)
    assert intr and intr[0].value["kind"] == "clarify"
    questions = intr[0].value["questions"]
    assert 1 <= len(questions) <= 3 and all(q["question"] for q in questions)
    snap = await graph.aget_state(c)
    assert snap.next == ("clarify",)                    # paused AT the clarify node

    out = await graph.ainvoke(Command(resume=["Software Engineer", "Austin"]), c)
    assert not interrupted(out)
    notes = out["result"]["run_notes"]
    assert [q["answer"] for q in notes["questions_asked"]] == ["Software Engineer", "Austin"]
    assert out["result"]["brief"]["request"]["location"] == "Austin"


async def test_vague_answer_does_not_loop_and_is_logged_as_assumption(fake_llm, fake_adzuna):
    fake_adzuna([raw_job(i, title="Software Engineer Data Analyst") for i in range(60)])
    graph = build_graph(MemorySaver())
    c = cfg("t3")
    await graph.ainvoke({"request": {"role": "Engineer", "location": "Texas"}}, c)
    out = await graph.ainvoke(Command(resume=["any", "not sure"]), c)
    assert not interrupted(out)                         # no second pause
    assert any("Interpreted vague answers" in a for a in out["result"]["run_notes"]["assumptions"])


async def test_unknown_country_after_max_rounds_fails_gracefully(fake_llm, fake_adzuna):
    fake_adzuna([])
    graph = build_graph(MemorySaver())
    c = cfg("t4")
    out = await graph.ainvoke({"request": {"role": "Data Analyst", "location": "Narnia"}}, c)
    for _ in range(5):
        if not interrupted(out):
            break
        out = await graph.ainvoke(Command(resume=["not sure"]), c)
    assert out["result"]["status"] == "failed"
    assert "country" in out["result"]["message"].lower()


async def test_second_pause_lets_user_edit_the_plan(fake_llm, fake_adzuna):
    adz = fake_adzuna(pool_120())
    graph = build_graph(MemorySaver())
    c = cfg("t5")
    out = await graph.ainvoke({"request": {"role": "Data Analyst", "location": "Bangalore"}, "require_plan_approval": True}, c)
    intr = interrupted(out)
    assert intr[0].value["kind"] == "approve_plan"
    assert adz.calls == []                               # nothing fetched before approval
    out = await graph.ainvoke(Command(resume={"plan": {"title_variants": ["Data Analyst"], "target_postings": 50}}), c)
    assert out["result"]["status"] == "completed"
    assert any("edited the search plan" in a for a in out["result"]["run_notes"]["assumptions"])
    assert all(call[2]["title_only"] == "Data Analyst" for call in adz.calls)


async def test_broadening_is_bounded_to_two_retries_then_continues_with_what_exists(fake_llm, fake_adzuna):
    # only 8 postings, all 100 days old: invisible to the first 60-day plan, visible after widening
    fake_adzuna([raw_job(i, age_days=100) for i in range(8)])
    graph = build_graph(MemorySaver())
    out = await graph.ainvoke({"request": {"role": "Data Analyst", "location": "Bangalore"}}, cfg("t6"))
    notes = out["result"]["run_notes"]
    assert out["result"]["status"] == "completed"
    assert notes["search_attempts"] == 3                  # 1 initial + exactly 2 retries
    assert len(notes["broadening_steps"]) == 2
    assert notes["postings_analysed_relevant"] == 8
    assert all(i["confidence"] == "Low" for i in out["result"]["brief"]["insights"])


async def test_no_postings_at_all_returns_insufficient_data(fake_llm, fake_adzuna):
    fake_adzuna([])
    graph = build_graph(MemorySaver())
    out = await graph.ainvoke({"request": {"role": "Data Analyst", "location": "Bangalore"}}, cfg("t7"))
    assert out["result"]["status"] == "insufficient_data" and out["result"]["brief"] is None


async def test_jobs_api_outage_fails_gracefully_without_crashing(fake_llm, fake_adzuna):
    fake_adzuna([], fail=True)
    graph = build_graph(MemorySaver())
    out = await graph.ainvoke({"request": {"role": "Data Analyst", "location": "Bangalore"}}, cfg("t8"))
    assert out["result"]["status"] == "failed"
    assert "unavailable" in out["result"]["message"]


async def test_failed_analysis_batch_is_reported_and_caps_confidence(fake_llm, fake_adzuna):
    fake_adzuna(pool_120())
    fake_llm.fail_batches = {2}
    graph = build_graph(MemorySaver())
    out = await graph.ainvoke({"request": {"role": "Data Analyst", "location": "Bangalore"}}, cfg("t9"))
    res = out["result"]
    assert res["status"] == "completed"
    assert res["run_notes"]["analysis_batches"]["failed"] == 1
    assert any("batch 2 failed" in w for w in res["run_notes"]["warnings"])
    assert "High" not in {i["confidence"] for i in res["brief"]["insights"]}


async def test_invented_numbers_are_rejected_and_replaced_by_templates(fake_llm, fake_adzuna):
    fake_adzuna(pool_120())
    fake_llm.bad_brief = True
    graph = build_graph(MemorySaver())
    out = await graph.ainvoke({"request": {"role": "Data Analyst", "location": "Bangalore"}}, cfg("t10"))
    res = out["result"]
    assert res["status"] == "completed"
    text = " ".join(i["text"] for i in res["brief"]["insights"])
    assert "98765" not in text
    assert any("assembled from templates" in w for w in res["run_notes"]["warnings"])


async def test_paused_run_survives_a_restart_with_sqlite_checkpointer(fake_llm, fake_adzuna, tmp_path):
    fake_adzuna([raw_job(i, title="Software Engineer Data Analyst") for i in range(60)])
    db = str(tmp_path / "cp.sqlite")
    c = cfg("t11")
    async with AsyncSqliteSaver.from_conn_string(db) as saver:
        graph = build_graph(saver)
        out = await graph.ainvoke({"request": {"role": "Engineer", "location": "Texas"}}, c)
        assert interrupted(out)
    # "restart": brand-new saver + graph objects on the same file
    async with AsyncSqliteSaver.from_conn_string(db) as saver:
        graph = build_graph(saver)
        snap = await graph.aget_state(c)
        assert snap.next == ("clarify",)
        out = await graph.ainvoke(Command(resume=["Software Engineer", "Austin"]), c)
        assert out["result"]["status"] == "completed"


async def test_reposts_are_deduplicated_but_separate_openings_are_kept(fake_llm, fake_adzuna):
    base = [raw_job(i, company="Acme Ltd") for i in range(30)]               # 30 distinct openings, same employer
    reposts = [dict(r, id=r["id"] + 5000) for r in base[:10]]                  # same text re-posted under new ids
    same_id = [dict(base[0])]                                                  # same Adzuna id returned twice
    fake_adzuna(base + reposts + same_id)
    graph = build_graph(MemorySaver())
    out = await graph.ainvoke({"request": {"role": "Data Analyst", "location": "Bangalore"}}, cfg("t12"))
    assert out["result"]["run_notes"]["postings_fetched_unique"] == 30


async def test_more_than_200_postings_are_split_into_parallel_batches_and_merged(fake_llm, fake_adzuna):
    fake_adzuna([raw_job(i, salary=(i % 3 == 0)) for i in range(450)])
    graph = build_graph(MemorySaver())
    c = cfg("t13")
    await graph.ainvoke({"request": {"role": "Data Analyst", "location": "Bangalore"}, "require_plan_approval": True}, c)
    out = await graph.ainvoke(Command(resume={"plan": {"target_postings": 300}}), c)
    notes = out["result"]["run_notes"]
    assert notes["postings_fetched_unique"] == 300
    assert notes["analysis_batches"] == {"total": 6, "succeeded": 6, "failed": 0}
    assert notes["postings_analysed_relevant"] == 300
    skills = {s["skill"]: s["postings_count"] for s in out["result"]["brief"]["recommendations"]["top_skills"]}
    assert skills["SQL"] == 300                      # merged across all batches, once per posting


async def test_thin_pay_data_is_flagged_and_pay_and_volume_findings_always_appear(fake_llm, fake_adzuna):
    # 40 relevant postings but only 5 disclose pay
    fake_adzuna([raw_job(i, salary=(i < 5)) for i in range(40)])
    graph = build_graph(MemorySaver())
    out = await graph.ainvoke({"request": {"role": "Data Analyst", "location": "Bangalore"}}, cfg("t14"))
    brief = out["result"]["brief"]
    assert brief["recommendations"]["salary_band"]["confidence"] == "Low"
    ids = [i["id"] for i in brief["insights"]]
    assert "demand_volume" in ids and "pay_range" in ids
    pay = next(i for i in brief["insights"] if i["id"] == "pay_range")
    assert pay["confidence"] == "Low" and pay["postings_count"] == 5
    # short ad snippets: skill findings can never be High, and the brief says why
    assert all(i["confidence"] != "High" for i in brief["insights"] if i["category"] == "skills")
    assert any("lower bounds" in a for a in out["result"]["run_notes"]["assumptions"])


async def test_keyword_scan_recovers_skills_the_model_missed(fake_llm, fake_adzuna):
    fake_llm.no_skills = True                     # the model extracts nothing at all
    fake_adzuna([raw_job(i) for i in range(40)])  # every ad literally names SQL, Python, Power BI, Postgres(QL)
    graph = build_graph(MemorySaver())
    out = await graph.ainvoke({"request": {"role": "Data Analyst", "location": "Bangalore"}}, cfg("t15"))
    brief = out["result"]["brief"]
    skills = {s["skill"]: s["postings_count"] for s in brief["recommendations"]["top_skills"]}
    assert skills["SQL"] == 40 and skills["Python"] == 40 and skills["Power BI"] == 40 and skills["PostgreSQL"] == 40
    assert any("keyword scan" in a and "lower bounds" in a for a in out["result"]["run_notes"]["assumptions"])
    posts = (await graph.aget_state(cfg("t15"))).values["analysed_postings"]
    assert "SQL" in posts[0]["skills_from_scan"]
    assert all(i["confidence"] != "High" for i in brief["insights"] if i["category"] == "skills")