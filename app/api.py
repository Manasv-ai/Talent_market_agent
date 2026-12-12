"""FastAPI app: JSON API around the LangGraph agent + the static UI.

Flow
----
POST /api/runs                -> 202 {thread_id}; the agent runs in the background
GET  /api/runs/{id}           -> poll: running | awaiting_input | completed | insufficient_data | failed
POST /api/runs/{id}/resume    -> answer a pause (clarifying questions or plan approval)
GET  /api/runs/{id}/brief.md  -> the brief rendered as Markdown
GET  /api/runs/{id}/postings  -> the per-posting table behind every number
"""
from __future__ import annotations

import asyncio
import logging
import os
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from . import adzuna
from .config import get_settings
from .countries import SUPPORTED_COUNTRIES, is_supported
from .graph import build_graph
from .ratelimit import SlidingWindowLimiter
from .render import render_markdown
from .schemas import HiringRequestIn, ResumeIn

log = logging.getLogger("scout")
STATIC = Path(__file__).resolve().parent.parent / "static"


@dataclass
class RunInfo:
    progress: list[str] = field(default_factory=list)
    running: bool = False
    error: str | None = None
    task: asyncio.Task | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    Path(s.checkpoint_db).parent.mkdir(parents=True, exist_ok=True)
    app.state.runs = {}
    app.state.run_limiter = SlidingWindowLimiter(s.runs_per_ip_per_hour, 3600)
    app.state.req_limiter = SlidingWindowLimiter(s.requests_per_ip_per_minute, 60)
    async with AsyncSqliteSaver.from_conn_string(s.checkpoint_db) as saver:
        app.state.graph = build_graph(saver)
        yield
    client = adzuna._client
    if client:
        await client.aclose()
        adzuna.set_client(None)


app = FastAPI(title="Talent Market Scout", version="1.0.0", lifespan=lifespan)
_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_methods=["GET", "POST"], allow_headers=["*"])


# ------------------------------------------------------------------ helpers
def client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    return fwd.split(",")[0].strip() or (request.client.host if request.client else "unknown")


@app.middleware("http")
async def limit_requests(request: Request, call_next):
    if request.url.path.startswith("/api/") and request.url.path != "/api/health":
        ok, wait = request.app.state.req_limiter.hit(client_ip(request))
        if not ok:
            return JSONResponse({"detail": "Too many requests. Slow down."}, status_code=429, headers={"Retry-After": str(wait)})
    return await call_next(request)


def _cfg(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}, "max_concurrency": get_settings().llm_max_concurrency}


async def _drive(app: FastAPI, thread_id: str, payload: Any) -> None:
    """Run the graph in the background until it finishes or pauses, recording which nodes completed."""
    info: RunInfo = app.state.runs[thread_id]
    info.running, info.error = True, None
    try:
        async for chunk in app.state.graph.astream(payload, _cfg(thread_id), stream_mode="updates"):
            for node in chunk:
                if node != "__interrupt__":
                    info.progress.append(node)
    except Exception as exc:  # noqa: BLE001
        log.exception("run %s crashed", thread_id)
        info.error = f"The agent hit an unexpected error ({type(exc).__name__}). You can retry the run."
    finally:
        info.running = False


def _launch(app: FastAPI, thread_id: str, payload: Any) -> None:
    info = app.state.runs.setdefault(thread_id, RunInfo())
    info.task = asyncio.create_task(_drive(app, thread_id, payload))   # keep a reference so it is not GC'd


def _ensure_capacity(app: FastAPI) -> None:
    if sum(1 for r in app.state.runs.values() if r.running) >= get_settings().max_concurrent_runs:
        raise HTTPException(503, "The service is busy with other runs. Please retry in a minute.", headers={"Retry-After": "30"})


async def _snapshot(app: FastAPI, thread_id: str) -> dict[str, Any]:
    info: RunInfo | None = app.state.runs.get(thread_id)
    snap = await app.state.graph.aget_state(_cfg(thread_id))
    if not snap.values and info is None:
        raise HTTPException(404, "Unknown run id.")
    out: dict[str, Any] = {"thread_id": thread_id, "progress": info.progress if info else [], "interrupt": None,
                           "result": None, "error": None}
    interrupts = [i for t in snap.tasks for i in t.interrupts]
    if info and info.running:
        out["status"] = "running"
    elif interrupts:
        out["status"], out["interrupt"] = "awaiting_input", interrupts[0].value
    elif snap.next:
        out["status"] = "failed"          # stopped mid-run (crash or server restart): can be continued
        out["error"] = (info.error if info and info.error else "The run was interrupted. Call /continue to resume it.")
        out["can_continue"] = True
    else:
        res = snap.values.get("result")
        out["status"] = (res or {}).get("status", "failed")
        out["result"] = res
    return out


# ------------------------------------------------------------------ routes
@app.get("/api/health")
async def health():
    s = get_settings()
    return {"ok": True, "gemini_configured": s.gemini_configured, "adzuna_configured": s.adzuna_configured,
            "models": {"primary": s.primary_model, "fallback": s.fallback_model}}


@app.get("/api/countries")
async def countries():
    return [{"code": c, "name": n, "currency": cur} for c, (n, cur) in sorted(SUPPORTED_COUNTRIES.items(), key=lambda kv: kv[1][0])]


@app.post("/api/runs", status_code=202)
async def start_run(body: HiringRequestIn, request: Request):
    s = get_settings()
    if not (s.gemini_configured and s.adzuna_configured):
        raise HTTPException(503, "The server is missing its Gemini or Adzuna API credentials.")
    if body.country and not is_supported(body.country):
        raise HTTPException(422, "Unsupported country code. See GET /api/countries.")
    ok, wait = request.app.state.run_limiter.hit(client_ip(request))
    if not ok:
        raise HTTPException(429, f"Run limit reached for this IP ({s.runs_per_ip_per_hour} per hour).", headers={"Retry-After": str(wait)})
    _ensure_capacity(request.app)
    thread_id = uuid.uuid4().hex
    payload = {"request": {k: v for k, v in body.model_dump().items() if k != "require_plan_approval"},
               "require_plan_approval": body.require_plan_approval}
    request.app.state.runs[thread_id] = RunInfo()
    _launch(request.app, thread_id, payload)
    return {"thread_id": thread_id, "status": "running"}


@app.get("/api/runs/{thread_id}")
async def get_run(thread_id: str, request: Request):
    return await _snapshot(request.app, thread_id)


@app.post("/api/runs/{thread_id}/resume", status_code=202)
async def resume_run(thread_id: str, body: ResumeIn, request: Request):
    snap = await _snapshot(request.app, thread_id)
    if snap["status"] != "awaiting_input":
        raise HTTPException(409, f"Run is not waiting for input (status: {snap['status']}).")
    kind = snap["interrupt"]["kind"]
    if kind == "clarify":
        if body.answers is None:
            raise HTTPException(422, "This run is waiting for answers: send {\"answers\": [\"...\"]}.")
        resume: Any = body.answers[: len(snap["interrupt"]["questions"])]
    elif kind == "approve_plan":
        if body.plan_edits is not None:
            resume = {"plan": body.plan_edits.model_dump(exclude_none=True)}
        elif body.approve_plan:
            resume = {"approve": True}
        else:
            raise HTTPException(422, "This run is waiting for plan approval: send {\"approve_plan\": true} or {\"plan_edits\": {...}}.")
    else:  # pragma: no cover
        raise HTTPException(409, "Unknown pause type.")
    _ensure_capacity(request.app)
    _launch(request.app, thread_id, Command(resume=resume))
    return {"thread_id": thread_id, "status": "running"}


@app.post("/api/runs/{thread_id}/continue", status_code=202)
async def continue_run(thread_id: str, request: Request):
    """Re-run from the last checkpoint after a crash or restart (completed work is not repeated)."""
    snap = await _snapshot(request.app, thread_id)
    if not snap.get("can_continue"):
        raise HTTPException(409, f"Nothing to continue (status: {snap['status']}).")
    _ensure_capacity(request.app)
    _launch(request.app, thread_id, None)
    return {"thread_id": thread_id, "status": "running"}


@app.get("/api/runs/{thread_id}/brief.md", response_class=PlainTextResponse)
async def brief_markdown(thread_id: str, request: Request):
    snap = await _snapshot(request.app, thread_id)
    if not snap["result"]:
        raise HTTPException(409, f"No result yet (status: {snap['status']}).")
    return PlainTextResponse(render_markdown(snap["result"]), media_type="text/markdown; charset=utf-8")


@app.get("/api/runs/{thread_id}/postings")
async def run_postings(thread_id: str, request: Request):
    await _snapshot(request.app, thread_id)
    snap = await request.app.state.graph.aget_state(_cfg(thread_id))
    return {"thread_id": thread_id, "postings": snap.values.get("analysed_postings", [])}


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(STATIC / "index.html")
