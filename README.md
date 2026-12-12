# Talent Market Scout

A human-in-the-loop AI agent (LangGraph + LangChain + Gemini) that turns a hiring request such as
*"Data Analyst, Bangalore"* into an evidence-backed **talent market brief**: how many jobs are open, what they
pay, which skills employers ask for, and how hard the role will be to hire. Output is **JSON first**
(Markdown is rendered from it), served through a FastAPI JSON API and a small web UI.

- **Data:** live postings from the [Adzuna API](https://developer.adzuna.com/) (18 countries).
- **LLM:** Gemini 2.5 Flash, with Gemini 2.5 Flash-Lite as a fallback model.
- **Design rule:** the LLM *extracts and writes*; every number (counts, medians, shares, confidence) is computed
  in plain Python from the postings, then checked against the prose.

## How it works

```mermaid
flowchart TD
  S([start]) --> A[assess_request]
  A -->|unclear| C[clarify<br/>PAUSE 1: interrupt]
  C -->|answers| A
  A -->|clear| P[plan_search]
  P -->|optional| AP[approve_plan<br/>PAUSE 2: interrupt]
  P --> F
  AP --> F[fetch_postings<br/>tool-calling sub-graph]
  F -->|too few, retries left| B[broaden_search]
  B --> F
  F -->|enough, or retries used up| PA[prepare_analysis]
  PA -->|Send x N| AB[analyse_batch xN parallel]
  AB --> M[merge_analysis<br/>deterministic stats]
  M --> W[write_brief]
  W --> Z[finalize]
  M -->|0 relevant| Z
  F -->|0 postings / API down| Z
  Z --> E([end])
```

| Step | What happens |
|---|---|
| `assess_request` | Gemini decides if the request is clear (specific role, one supported country, location scope) and normalises it. Hard rules (valid country, max 3 questions, max 2 rounds) are enforced in code. |
| `clarify` | `interrupt()` pauses the graph with 1-3 questions (with tappable options). `Command(resume=answers)` continues; the answers go back to `assess_request`. Vague answers are not re-asked: they become logged assumptions. |
| `plan_search` / `approve_plan` | Title variants, date window, radius, target size. Optional second pause lets the user edit the plan. |
| `fetch_postings` | A sub-graph where **Gemini decides which `search_jobs` tool calls to make** (one per title variant, paging as needed). Results are merged and de-duplicated by a state reducer. Falls back to a deterministic sweep if the model never calls the tool. |
| routing | Fewer than `MIN_POSTINGS` (20) title-matching postings → `broaden_search` (wider dates/radius, seniority dropped, related titles added), at most **2** retries, then continue and say so in the brief. |
| `analyse_batch` | Postings are split into batches of 50 and analysed **in parallel with `Send`**: relevant? canonical title? skills? |
| `merge_analysis` | Pure Python: first a **keyword scan** (`app/skill_scan.py`) adds well-known skills literally named in each relevant posting to what Gemini extracted; then relevant counts, recency, top employers, salary median/quartiles, and skill counts (once per posting, spelling variants merged). |
| `write_brief` | Gemini picks findings and writes prose from a fixed fact table; numbers in the prose are verified against the facts, otherwise it retries and finally falls back to templates. |

### State
`app/state.py` documents every field and its reducer (`postings` de-duplicates, `batch_results` and `warnings`
accumulate across parallel branches). State holds plain dicts so the SQLite checkpointer can persist it.

### Confidence tags (thresholds are set in `app/analysis.py`)
| Finding type | High | Medium | Low |
|---|---|---|---|
| Volume, recency, employers, pay disclosure (base = relevant postings) | ≥ 30 | 10-29 | < 10 |
| Pay range (k = postings disclosing pay) | k ≥ 30 and IQR/median ≤ 0.5 | k ≥ 10 | k < 10 |
| Skill share | ≥ 30 relevant and skill in ≥ 10 | ≥ 10 relevant and skill in ≥ 3 | otherwise |

Nothing is rated above Medium if an analysis batch failed or > 20% of postings are unclassified. The hiring outlook
confidence never exceeds Medium because there is no candidate-supply data.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env            # then fill in GOOGLE_API_KEY, ADZUNA_APP_ID, ADZUNA_APP_KEY
python -m scripts.check_keys    # confirms both credentials work
uvicorn app.api:app --reload    # http://localhost:8000
pytest                          # 41 offline tests (fake Gemini + fake Adzuna)
```

Keys: [Google AI Studio](https://aistudio.google.com/apikey) · [Adzuna signup](https://developer.adzuna.com/signup).
Never commit `.env`.

## JSON API

| Method & path | Purpose |
|---|---|
| `POST /api/runs` | Start. Body: `role`, `location` (required); `country`, `seniority`, `work_mode`, `currency`, `notes`, `require_plan_approval`. Returns `202 {thread_id}` |
| `GET /api/runs/{id}` | Poll. `status` = `running` · `awaiting_input` (with `interrupt`) · `completed` · `insufficient_data` · `failed`; `result` when finished |
| `POST /api/runs/{id}/resume` | Answer a pause: `{"answers": ["..."]}` or `{"approve_plan": true}` / `{"plan_edits": {...}}` |
| `POST /api/runs/{id}/continue` | Re-run from the last checkpoint after a crash/restart |
| `GET /api/runs/{id}/brief.md` | Markdown rendering |
| `GET /api/runs/{id}/postings` | Per-posting table (relevance, skills, normalised salary) behind every number |
| `GET /api/countries`, `GET /api/health` | Supported countries; config status |

```bash
curl -s -XPOST localhost:8000/api/runs -H 'content-type: application/json' \
  -d '{"role":"Data Analyst","location":"Bangalore"}'
curl -s localhost:8000/api/runs/<thread_id>
```

Result envelope: `{status, message, brief, run_notes}`. `brief` = `meta`, `request`, `summary`, `insights[]`
(`confidence`, `postings_count`, `postings_base`, `evidence[]`), `recommendations` (title, salary band, top skills),
`hiring_outlook`, `market_data`, `run_notes`. Schemas: `app/schemas.py`.

## Deploy on Render

1. Push to a public GitHub repo, then **New → Blueprint** and select it (`render.yaml`).
2. Set `GOOGLE_API_KEY`, `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` in the dashboard.
3. The blueprint mounts a 1 GB disk at `/var/data` for the SQLite checkpoint file so paused runs survive restarts
   (persistent disks need a paid instance). Keep **one worker**.

Abuse protection (your Gemini key pays for each run): per-IP limits (`RUNS_PER_IP_PER_HOUR`,
`REQUESTS_PER_IP_PER_MINUTE`) and a cap on simultaneous runs (`MAX_CONCURRENT_RUNS`). All settings are in `.env.example`.

## Known limitations

- **Snippets, not full ads.** Adzuna returns ~500-character descriptions, so skills are under-counted even after the
  keyword scan (which only recovers skills that appear in the snippet). Skill findings are capped at Medium and the run notes
  say so. Scraping full pages is out of scope (site terms).
- **Skill scan scope.** It matches a fixed list of ~120 well-known skills as whole words. Skills outside the list rely on
  Gemini. Ambiguous words ("Go", "R", "Excel", "Spring") are only matched in unambiguous forms, which can miss some real uses.
- **Sample, not census.** Postings are the top results per query, not a random sample. The brief also reports Adzuna's
  total match count for context.
- **Outlook is demand-side only.** There is no candidate-supply data, so "Hard to fill / Competitive / Favourable" is a
  reasoned heuristic and is capped at Medium confidence.
- **Pay.** Adzuna-*predicted* salaries are excluded. Values under 500 are treated as hourly (×2080); values more
  than 8× from the median are dropped. Both are heuristics and are reported in run notes. No FX conversion: pay is in the
  local currency, and a different requested currency is logged as an assumption.
- **Relevance screen.** The "enough postings?" decision uses a title-token screen (cheap, deterministic); final
  relevance is judged by the LLM.
- **Single process.** Run tracking and rate limits are in memory. A run interrupted mid-flight can be resumed with `/continue`.
- **Not exercised live in development.** The suite uses fakes. Run `python -m scripts.check_keys` and one real scan
  before relying on it.