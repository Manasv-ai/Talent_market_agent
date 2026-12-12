import httpx
import pytest

from app.adzuna import AdzunaClient, AdzunaError, to_posting


def client_with(handler, **kw):
    sleeps = []

    async def fake_sleep(s):
        sleeps.append(s)

    c = AdzunaClient("id", "SECRETKEY", min_interval=0, transport=httpx.MockTransport(handler), sleep=fake_sleep, **kw)
    return c, sleeps


async def test_retries_429_then_succeeds_and_honours_retry_after():
    n = {"calls": 0}

    def handler(req):
        n["calls"] += 1
        if n["calls"] < 3:
            return httpx.Response(429, headers={"Retry-After": "7"})
        return httpx.Response(200, json={"count": 1, "results": []})

    c, sleeps = client_with(handler)
    data = await c.search("in", 1, {"title_only": "data analyst"})
    assert data["count"] == 1 and n["calls"] == 3
    assert any(s >= 7 for s in sleeps)


async def test_gives_up_after_max_attempts_with_retryable_error():
    c, _ = client_with(lambda req: httpx.Response(500), max_attempts=3)
    with pytest.raises(AdzunaError) as e:
        await c.search("in", 1, {})
    assert e.value.retryable


async def test_timeouts_are_retried():
    n = {"c": 0}

    def handler(req):
        n["c"] += 1
        if n["c"] == 1:
            raise httpx.ReadTimeout("slow")
        return httpx.Response(200, json={"count": 0, "results": []})

    c, _ = client_with(handler)
    assert (await c.search("us", 1, {}))["count"] == 0 and n["c"] == 2


async def test_bad_credentials_fail_fast_without_leaking_key():
    n = {"c": 0}

    def handler(req):
        n["c"] += 1
        return httpx.Response(401, text="nope")

    c, _ = client_with(handler)
    with pytest.raises(AdzunaError) as e:
        await c.search("in", 1, {})
    assert n["c"] == 1 and not e.value.retryable and "SECRETKEY" not in str(e.value)


async def test_empty_params_are_not_sent():
    seen = {}

    def handler(req):
        seen.update(dict(req.url.params))
        return httpx.Response(200, json={"count": 0, "results": []})

    c, _ = client_with(handler)
    await c.search("in", 2, {"title_only": "data analyst", "where": "", "distance": 0, "max_days_old": 30})
    assert "where" not in seen and "distance" not in seen
    assert seen["title_only"] == "data analyst" and seen["max_days_old"] == "30" and seen["results_per_page"] == "50"


def test_to_posting_cleans_html_and_flags():
    p = to_posting({"id": 7, "title": "<strong>Data</strong> Analyst", "company": {"display_name": "Acme"},
                    "location": {"display_name": "Pune"}, "description": "Use <strong>SQL</strong>",
                    "salary_min": "500000", "salary_max": 700000.0, "salary_is_predicted": "1",
                    "created": "2026-12-01T00:00:00Z", "redirect_url": "https://x"}, "in")
    assert p["id"] == "in:7" and p["title"] == "Data Analyst" and p["description"] == "Use SQL"
    assert p["salary_is_predicted"] is True and p["salary_min"] == 500000.0
