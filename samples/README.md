# Sample runs

Real output from the agent (live Gemini + Adzuna), generated with `python -m scripts.make_samples`.
Generated 2026-12-13. Nothing here was edited by hand.

| Run | Type | Request | Questions asked | Relevant postings | Outlook |
|---|---|---|---|---|---|
| [01-data-analyst-bangalore](01-data-analyst-bangalore/) | Clear request (no pause expected) | Data Analyst, Bangalore | 1 | 40 | Competitive |
| [02-engineer-texas](02-engineer-texas/) | Ambiguous request (clarifying pause expected) | Engineer, Texas | 2 | 97 | Competitive |

Each folder contains:

- `brief.json`: the structured market brief (summary, findings with confidence and posting counts, recommendations, outlook, run notes)
- `brief.md`: the same brief as readable Markdown
- `questions.md`: the clarifying questions the agent asked and the answers given
- `request.json`: the request that was submitted
- `evidence_postings.json`: every posting analysed (title, employer, link, relevance, skills, normalised salary), so each number can be traced
