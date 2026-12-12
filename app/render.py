"""Render the JSON brief as readable Markdown."""
from __future__ import annotations

from typing import Any


def _money(v: float, cur: str) -> str:
    return f"{cur} {v:,.0f}"


def render_markdown(result: dict[str, Any]) -> str:
    brief = result.get("brief")
    if not brief:
        return f"# No brief generated\n\n{result.get('message', '')}\n"
    req, rec, out, notes = brief["request"], brief["recommendations"], brief["hiring_outlook"], brief["run_notes"]
    lines = [f"# Talent market brief: {req['role']}, {req['location']}", "",
             f"*Generated {brief['meta']['generated_at']} from {brief['meta']['data_source']}*", "",
             "## Summary", "", brief["summary"], "", f"## Hiring outlook: {out['rating']} ({out['confidence']} confidence)", "", out["reason"], "",
             "## Insights", ""]
    for i in brief["insights"]:
        lines.append(f"- **[{i['confidence']}]** {i['text']} *(based on {i['postings_count']} postings)*")
    lines += ["", "## Recommendations", "", f"- **Suggested job title:** {rec['suggested_title']}"]
    band = rec["salary_band"]
    if band:
        lines.append(f"- **Salary band (annual, middle 50%):** {_money(band['low'], band['currency'])} to "
                     f"{_money(band['high'], band['currency'])}, median {_money(band['median'], band['currency'])} "
                     f"({band['based_on_postings']} postings disclose pay; {band['confidence']} confidence"
                     + ("; directional only)" if band["confidence"] == "Low" else ")"))
    else:
        lines.append("- **Salary band:** not enough postings disclose pay to recommend one")
    lines.append("- **Skills to lead the job description with:** " +
                 ", ".join(f"{s['skill']} ({s['share_pct']}%)" for s in rec["top_skills"]))
    lines += ["", "## Run notes", ""]
    if notes["questions_asked"]:
        lines.append("**Questions asked**")
        lines += [f"- {q['question']} → *{q['answer']}*" for q in notes["questions_asked"]]
        lines.append("")
    lines += [f"- Postings fetched (unique): {notes['postings_fetched_unique']}; analysed as relevant: "
              f"{notes['postings_analysed_relevant']}; excluded as irrelevant: {notes['postings_excluded_irrelevant']}",
              f"- Search attempts: {notes['search_attempts']}"]
    lines += [f"- Broadening: {b}" for b in notes["broadening_steps"]]
    lines += [f"- Assumption: {a}" for a in notes["assumptions"]]
    lines += [f"- Pay: {n}" for n in notes["salary_notes"]]
    lines += [f"- ⚠ {w}" for w in notes["warnings"]]
    return "\n".join(lines) + "\n"