"""Small, dependency-free text helpers (HTML clean-up, title matching, fingerprints)."""
from __future__ import annotations

import html
import re

_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")
SENIORITY_WORDS = {
    "senior", "sr", "junior", "jr", "lead", "principal", "staff", "associate",
    "entry", "head", "chief", "intern", "graduate", "trainee",
}


def strip_html(text: str | None) -> str:
    """Adzuna wraps matched keywords in <strong>; remove tags and entities."""
    return _WS.sub(" ", html.unescape(_TAG.sub("", text or ""))).strip()


def tokens(text: str) -> list[str]:
    out = []
    for t in re.findall(r"[a-z0-9+#]+", (text or "").lower()):
        if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]  # crude plural folding: analysts -> analyst
        out.append(t)
    return out


def title_matches(title: str, variants: list[str]) -> bool:
    """True if every word of at least one title variant appears in the posting title."""
    title_tokens = set(tokens(title))
    for v in variants:
        vt = set(tokens(v))
        if vt and vt <= title_tokens:
            return True
    return False


def strip_seniority(title: str) -> str:
    kept = [w for w in title.split() if re.sub(r"\W", "", w.lower()) not in SENIORITY_WORDS]
    return " ".join(kept).strip()


def fingerprint(title: str, company: str, location: str, description: str = "") -> str:
    """Near-duplicate key for the same job re-posted on another board or by an agency.

    Title + employer + city alone would wrongly merge *separate* openings (a company hiring four
    analysts in one city), so the opening of the description text is part of the key: a re-post
    carries the same text, a different opening usually does not."""
    first_loc = re.split(r"[,/]", location or "")[0]
    norm = lambda s: " ".join(tokens(s))  # noqa: E731
    return f"{norm(title)}|{norm(company)}|{norm(first_loc)}|{' '.join(tokens(description)[:25])}"
