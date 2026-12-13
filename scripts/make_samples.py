"""Create the samples/ folder by running the two required scans against a live instance.

    python -m scripts.make_samples https://talent-market-agent.onrender.com
    python -m scripts.make_samples http://localhost:8000 --answers "Software Engineer" "Austin"

Run 1 is a clear request (no pause expected). Run 2 is ambiguous and pauses to ask questions: answer them in the
terminal, or pass --answers to answer automatically (in the order the questions appear).
Everything written comes straight from the API responses; nothing is edited or invented.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

RUNS = [
    {"slug": "01-data-analyst-bangalore", "kind": "Clear request (no pause expected)",
     "request": {"role": "Data Analyst", "location": "Bangalore"}},
    {"slug": "02-engineer-texas", "kind": "Ambiguous request (clarifying pause expected)",
     "request": {"role": "Engineer", "location": "Texas"}},
]
DONE = {"completed", "insufficient_data", "failed"}


def wait_for_server(client: httpx.Client, base: str) -> None:
    print(f"Connecting to {base} (a sleeping free-tier service can take a minute to wake) ...")
    deadline = time.time() + 150
    while time.time() < deadline:
        try:
            h = client.get(f"{base}/api/health")
            if h.status_code == 200:
                if not (h.json().get("gemini_configured") and h.json().get("adzuna_configured")):
                    sys.exit("The server is missing its Gemini or Adzuna keys.")
                return
        except httpx.HTTPError:
            pass
        time.sleep(4)
    sys.exit("Could not reach the server.")


def poll(client: httpx.Client, base: str, tid: str, timeout: int = 420) -> dict:
    seen = 0
    deadline = time.time() + timeout
    while time.time() < deadline:
        s = client.get(f"{base}/api/runs/{tid}").json()
        for step in s.get("progress", [])[seen:]:
            print(f"    - {step}")
        seen = len(s.get("progress", []))
        if s["status"] in DONE or s["status"] == "awaiting_input":
            return s
        time.sleep(2)
    sys.exit("Timed out waiting for the run.")


def answer(interrupt: dict, preset: list[str] | None) -> list[str]:
    questions = interrupt["questions"]
    if preset:
        return preset[: len(questions)]
    if not sys.stdin.isatty():
        sys.exit("The agent asked questions but there is no terminal to answer them. Re-run with --answers.")
    out = []
    for q in questions:
        print(f"\n  The agent asks: {q['question']}")
        for i, o in enumerate(q.get("options") or [], 1):
            print(f"    {i}) {o}")
        raw = input("  Your answer (type a number or your own text): ").strip()
        opts = q.get("options") or []
        out.append(opts[int(raw) - 1] if raw.isdigit() and 1 <= int(raw) <= len(opts) else raw)
    return out


def questions_md(notes: dict) -> str:
    qs = notes.get("questions_asked", [])
    if not qs:
        return "# Questions asked\n\nNone. The request was clear enough to search directly.\n"
    lines = ["# Questions asked", ""]
    for i, q in enumerate(qs, 1):
        lines += [f"{i}. **{q['question']}**", f"   Answer given: {q['answer']}", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base_url", help="e.g. https://talent-market-agent.onrender.com or http://localhost:8000")
    ap.add_argument("--out", default="samples", help="output folder (default: samples)")
    ap.add_argument("--answers", nargs="*", help="answers for the ambiguous run, in the order the questions appear")
    ap.add_argument("--no-postings", action="store_true", help="skip saving the per-posting evidence table")
    ap.add_argument("--pause", type=int, default=45, help="seconds to wait between runs, to stay under the Gemini per-minute quota")
    ap.add_argument("--skip-existing", action="store_true", help="do not redo a run whose folder already has brief.json")
    args = ap.parse_args()
    base, out = args.base_url.rstrip("/"), Path(args.out)

    with httpx.Client(timeout=60) as client:
        wait_for_server(client, base)
        summary = []
        first = True
        for run in RUNS:
            if args.skip_existing and (out / run["slug"] / "brief.json").exists():
                print(f"\n== {run['slug']}: already saved, skipping")
                b = json.loads((out / run["slug"] / "brief.json").read_text(encoding="utf-8"))
                summary.append((run, b["hiring_outlook"]["rating"], b["run_notes"]["postings_analysed_relevant"], len(b["run_notes"]["questions_asked"])))
                continue
            if not first and args.pause:
                print(f"\n(waiting {args.pause}s so the Gemini free-tier per-minute quota can recover)")
                time.sleep(args.pause)
            first = False
            print(f"\n== {run['slug']}: {run['request']['role']}, {run['request']['location']}")
            r = client.post(f"{base}/api/runs", json=run["request"])
            if r.status_code != 202:
                sys.exit(f"Could not start the run ({r.status_code}): {r.text[:200]}")
            tid = r.json()["thread_id"]
            state = poll(client, base, tid)
            while state["status"] == "awaiting_input":
                if state["interrupt"]["kind"] != "clarify":
                    sys.exit("Unexpected pause type.")
                ans = answer(state["interrupt"], args.answers if run["slug"].startswith("02") else None)
                client.post(f"{base}/api/runs/{tid}/resume", json={"answers": ans}).raise_for_status()
                state = poll(client, base, tid)
            if state["status"] != "completed":
                res = state.get("result") or {}
                detail = "\n".join(f"    warning: {w}" for w in (res.get("run_notes") or {}).get("warnings", [])[-3:])
                sys.exit(f"Run ended with status '{state['status']}' (run id {tid}): {res.get('message') or state.get('error')}\n{detail}\n"
                         "Wait a minute and re-run with --skip-existing to keep what already succeeded.")

            d = out / run["slug"]
            d.mkdir(parents=True, exist_ok=True)
            brief = state["result"]["brief"]
            (d / "request.json").write_text(json.dumps(run["request"], indent=2) + "\n", encoding="utf-8")
            (d / "brief.json").write_text(json.dumps(brief, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            (d / "brief.md").write_text(client.get(f"{base}/api/runs/{tid}/brief.md").text, encoding="utf-8")
            (d / "questions.md").write_text(questions_md(brief["run_notes"]), encoding="utf-8")
            if not args.no_postings:
                posts = client.get(f"{base}/api/runs/{tid}/postings").json()["postings"]
                (d / "evidence_postings.json").write_text(json.dumps(posts, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            n = brief["run_notes"]
            summary.append((run, brief["hiring_outlook"]["rating"], n["postings_analysed_relevant"], len(n["questions_asked"])))
            print(f"  saved {d}  (outlook {summary[-1][1]}, {summary[-1][2]} relevant postings, {summary[-1][3]} question(s))")

    rows = "\n".join(
        f"| [{r['slug']}]({r['slug']}/) | {r['kind']} | {r['request']['role']}, {r['request']['location']} | {q} | {rel} | {outlook} |"
        for r, outlook, rel, q in summary)
    (out / "README.md").write_text(
        "# Sample runs\n\nReal output from the agent (live Gemini + Adzuna), generated with `python -m scripts.make_samples`.\n"
        f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d')}. Nothing here was edited by hand.\n\n"
        "| Run | Type | Request | Questions asked | Relevant postings | Outlook |\n|---|---|---|---|---|---|\n"
        f"{rows}\n\nEach folder contains:\n\n"
        "- `brief.json`: the structured market brief (summary, findings with confidence and posting counts, recommendations, outlook, run notes)\n"
        "- `brief.md`: the same brief as readable Markdown\n"
        "- `questions.md`: the clarifying questions the agent asked and the answers given\n"
        "- `request.json`: the request that was submitted\n"
        "- `evidence_postings.json`: every posting analysed (title, employer, link, relevance, skills, normalised salary), so each number can be traced\n",
        encoding="utf-8")
    print(f"\nDone. Review the files in '{out}/', then: git add {out} && git commit -m \"Add sample runs\" && git push")


if __name__ == "__main__":
    main()