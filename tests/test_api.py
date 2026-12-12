"""HTTP-level tests: start -> poll -> pause -> resume -> result, plus guards."""
from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from tests.conftest import raw_job


@pytest.fixture
def client(monkeypatch, tmp_path, fake_llm, fake_adzuna):
    monkeypatch.setenv("GOOGLE_API_KEY", "x")
    monkeypatch.setenv("ADZUNA_APP_ID", "x")
    monkeypatch.setenv("ADZUNA_APP_KEY", "x")
    monkeypatch.setenv("CHECKPOINT_DB", str(tmp_path / "cp.sqlite"))
    monkeypatch.setenv("RUNS_PER_IP_PER_HOUR", "4")
    monkeypatch.setenv("MAX_CONCURRENT_RUNS", "10")
    get_settings.cache_clear()
    fake_adzuna([raw_job(i, title="Software Engineer Data Analyst") for i in range(60)])
    from app.api import app
    with TestClient(app) as c:
        yield c
    get_settings.cache_clear()


def wait(client, tid, until=("awaiting_input", "completed", "failed", "insufficient_data"), timeout=15):
    t0 = time.time()
    while time.time() - t0 < timeout:
        body = client.get(f"/api/runs/{tid}").json()
        if body["status"] in until:
            return body
        time.sleep(0.05)
    raise AssertionError("timed out")


def test_clear_run_returns_json_brief(client):
    r = client.post("/api/runs", json={"role": "Data Analyst", "location": "Bangalore"})
    assert r.status_code == 202
    tid = r.json()["thread_id"]
    body = wait(client, tid)
    assert body["status"] == "completed" and body["result"]["brief"]["insights"]
    assert "fetch_postings" in body["progress"] and "write_brief" in body["progress"]
    md = client.get(f"/api/runs/{tid}/brief.md")
    assert md.status_code == 200 and md.text.startswith("# Talent market brief")
    posts = client.get(f"/api/runs/{tid}/postings").json()["postings"]
    assert len(posts) == 60 and {"id", "relevant", "skills", "salary_annual"} <= set(posts[0])


def test_pause_and_resume_over_http(client):
    tid = client.post("/api/runs", json={"role": "Engineer", "location": "Texas"}).json()["thread_id"]
    body = wait(client, tid)
    assert body["status"] == "awaiting_input" and body["interrupt"]["kind"] == "clarify"
    assert client.post(f"/api/runs/{tid}/resume", json={"approve_plan": True}).status_code == 422   # wrong body for this pause
    r = client.post(f"/api/runs/{tid}/resume", json={"answers": ["Software Engineer", "Austin"]})
    assert r.status_code == 202
    body = wait(client, tid)
    assert body["status"] == "completed"
    assert client.post(f"/api/runs/{tid}/resume", json={"answers": ["x"]}).status_code == 409    # no longer paused


def test_plan_approval_pause_over_http(client):
    tid = client.post("/api/runs", json={"role": "Data Analyst", "location": "Bangalore", "require_plan_approval": True}).json()["thread_id"]
    body = wait(client, tid)
    assert body["interrupt"]["kind"] == "approve_plan" and body["interrupt"]["plan"]["title_variants"]
    bad = client.post(f"/api/runs/{tid}/resume", json={"plan_edits": {"max_days_old": 9999}})
    assert bad.status_code == 422                                         # validated before resuming
    client.post(f"/api/runs/{tid}/resume", json={"plan_edits": {"title_variants": ["Data Analyst"]}})
    assert wait(client, tid)["status"] == "completed"


def test_validation_and_unknown_ids(client):
    assert client.post("/api/runs", json={"role": "x", "location": "Pune"}).status_code == 422
    assert client.post("/api/runs", json={"role": "Data Analyst", "location": "Pune", "country": "zz"}).status_code == 422
    assert client.get("/api/runs/doesnotexist").status_code == 404
    assert client.get("/api/health").json()["ok"] is True
    assert any(c["code"] == "in" for c in client.get("/api/countries").json())


def test_per_ip_run_limit(client):
    codes = [client.post("/api/runs", json={"role": "Data Analyst", "location": "Bangalore"}).status_code for _ in range(6)]
    assert codes[:4] == [202] * 4 and 429 in codes[4:]


def test_missing_credentials_return_503(monkeypatch, client):
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    get_settings.cache_clear()
    r = client.post("/api/runs", json={"role": "Data Analyst", "location": "Bangalore"})
    assert r.status_code == 503


def test_busy_server_returns_503(monkeypatch, client):
    monkeypatch.setenv("MAX_CONCURRENT_RUNS", "0")
    get_settings.cache_clear()
    r = client.post("/api/runs", json={"role": "Data Analyst", "location": "Bangalore"})
    assert r.status_code == 503 and "Retry-After" in r.headers
