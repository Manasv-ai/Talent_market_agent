"""Deterministic market analysis. No LLM here, so every number is reproducible from the postings.

The LLM contributes *per-posting extraction* (relevant? which skills?) and *prose*.
Counts, salary statistics, shares, confidence tags and evidence links are all computed below.

Confidence rules (also documented in the README)
------------------------------------------------
count-type findings (volume, recency, employers, pay disclosure)   base = relevant postings
    High   >= 30 relevant postings      Medium  10-29       Low  < 10
pay range                                base = postings that disclose pay (k)
    High   k >= 30 AND spread (IQR / median) <= 0.5
    Medium k >= 10 (including large-k but wide-spread)       Low  k < 10
skill share                               base = relevant postings, matching = postings naming it
    High   base >= 30 AND matching >= 10
    Medium base >= 10 AND matching >= 3                      Low  otherwise
Cap: if any analysis batch failed or >20% of postings are unclassified, nothing is above Medium.
"""
from __future__ import annotations

import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any

HOURS_PER_YEAR = 2080
HOURLY_BELOW = 500            # a "salary" below this is almost certainly an hourly rate
OUTLIER_FACTOR = 8            # drop pay further than 8x from the median (data-entry errors)

# --------------------------------------------------------------------- skills
_ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "psql": "PostgreSQL", "pgsql": "PostgreSQL",
    "js": "JavaScript", "javascript": "JavaScript", "ecmascript": "JavaScript",
    "ts": "TypeScript", "typescript": "TypeScript",
    "node": "Node.js", "nodejs": "Node.js",
    "reactjs": "React", "react": "React",
    "vue": "Vue.js", "vuejs": "Vue.js",
    "angularjs": "Angular", "angular": "Angular",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes",
    "gcp": "Google Cloud", "googlecloud": "Google Cloud", "googlecloudplatform": "Google Cloud",
    "aws": "AWS", "amazonwebservices": "AWS",
    "azure": "Azure", "microsoftazure": "Azure",
    "msexcel": "Excel", "microsoftexcel": "Excel", "excel": "Excel", "advancedexcel": "Excel",
    "powerbi": "Power BI", "microsoftpowerbi": "Power BI", "mspowerbi": "Power BI",
    "ml": "Machine Learning", "machinelearning": "Machine Learning",
    "ai": "AI", "artificialintelligence": "AI",
    "genai": "Generative AI", "generativeai": "Generative AI",
    "golang": "Go", "go": "Go",
    "py": "Python", "python3": "Python", "python": "Python",
    "mssql": "SQL Server", "sqlserver": "SQL Server", "microsoftsqlserver": "SQL Server", "tsql": "SQL Server",
    "mysql": "MySQL", "mongo": "MongoDB", "mongodb": "MongoDB",
    "dotnet": ".NET", "net": ".NET", "netcore": ".NET", "dotnetcore": ".NET",
    "csharp": "C#", "c#": "C#", "cpp": "C++", "c++": "C++",
    "cicd": "CI/CD", "ci": "CI/CD", "continuousintegration": "CI/CD",
    "tableau": "Tableau", "sql": "SQL", "r": "R",
    "gitlab": "GitLab", "github": "GitHub", "git": "Git",
    "nlp": "NLP", "naturallanguageprocessing": "NLP",
    "etl": "ETL", "elt": "ETL",
    "bigquery": "BigQuery", "pyspark": "PySpark", "apachespark": "Spark", "spark": "Spark",
}
_COMPANY_SUFFIX = {"ltd", "limited", "inc", "llc", "pvt", "private", "corp", "corporation", "co", "plc", "gmbh", "llp", "lp"}


def skill_key(name: str) -> str:
    """Squash spelling variants: 'Node.js' / 'NodeJS' / 'node js' -> 'nodejs'."""
    return re.sub(r"[^a-z0-9+#]", "", re.sub(r"\(.*?\)", "", name.lower()))


def merge_skills(per_posting: dict[str, list[str]]) -> tuple[dict[str, int], dict[str, set[str]]]:
    """Count each skill ONCE per posting after merging spelling variants.

    Returns (counts by display name, posting ids by display name)."""
    variants: dict[str, Counter] = defaultdict(Counter)
    ids_by_key: dict[str, set[str]] = defaultdict(set)
    for pid, skills in per_posting.items():
        for s in skills:
            s = (s or "").strip()
            k = skill_key(s)
            if len(k) < 1 or len(s) > 60:
                continue
            variants[k][s] += 1
            ids_by_key[k].add(pid)
    counts: dict[str, int] = {}
    ids: dict[str, set[str]] = {}
    merged_name: dict[str, str] = {}
    for k, ctr in variants.items():
        # two keys may share one alias (e.g. 'node' + 'nodejs'): ids are unioned below
        merged_name[k] = _ALIASES.get(k) or ctr.most_common(1)[0][0]
    for k, display in merged_name.items():
        ids.setdefault(display, set()).update(ids_by_key[k])
    for display, s in ids.items():
        counts[display] = len(s)
    return counts, ids


def employer_key(name: str) -> str:
    toks = [t for t in re.findall(r"[a-z0-9]+", name.lower()) if t not in _COMPANY_SUFFIX]
    return " ".join(toks)


# --------------------------------------------------------------------- salary
def posting_salary(p: dict) -> tuple[float | None, str]:
    """Return (annual midpoint | None, status).

    status: none | predicted | disclosed | converted_hourly
    Adzuna's own *predicted* salaries are excluded: they are estimates, not employer disclosures.
    """

    def num(v: Any) -> float | None:
        try:
            f = float(v)
            return f if f > 0 else None
        except (TypeError, ValueError):
            return None

    lo, hi = num(p.get("salary_min")), num(p.get("salary_max"))
    vals = [v for v in (lo, hi) if v is not None]
    if not vals:
        return None, "none"
    if p.get("salary_is_predicted"):
        return None, "predicted"
    mid = sum(vals) / len(vals)
    if mid < HOURLY_BELOW:
        return mid * HOURS_PER_YEAR, "converted_hourly"
    return mid, "disclosed"


def percentile(sorted_vals: list[float], pct: float) -> float:
    k = (len(sorted_vals) - 1) * pct / 100
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def salary_stats(relevant: list[dict], currency: str) -> dict[str, Any]:
    mids: list[tuple[str, float]] = []
    counts = Counter()
    for p in relevant:
        mid, status = posting_salary(p)
        counts[status] += 1
        if mid is not None:
            mids.append((p["id"], mid))
    outliers = 0
    if len(mids) >= 5:
        med = statistics.median(v for _, v in mids)
        kept = [(i, v) for i, v in mids if med / OUTLIER_FACTOR <= v <= med * OUTLIER_FACTOR]
        outliers = len(mids) - len(kept)
        mids = kept
    values = sorted(v for _, v in mids)
    out: dict[str, Any] = {
        "currency": currency,
        "period": "annual",
        "postings_disclosing": len(values),
        "disclosure_pct": round(100 * len(values) / len(relevant), 1) if relevant else 0.0,
        "predicted_excluded": counts["predicted"],
        "converted_from_hourly": counts["converted_hourly"],
        "outliers_excluded": outliers,
        "pay_posting_ids": [i for i, _ in sorted(mids, key=lambda x: -x[1])][:200],
    }
    if values:
        med = statistics.median(values)
        p25, p75 = percentile(values, 25), percentile(values, 75)
        out.update(
            median=round(med), p25=round(p25), p75=round(p75), min=round(values[0]), max=round(values[-1]),
            spread_ratio=round((p75 - p25) / med, 3) if med else None,
        )
    return out


# --------------------------------------------------------------------- dates
def _parse(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc)
    except ValueError:
        return None


def recency_stats(relevant: list[dict], now: datetime) -> dict[str, Any]:
    ages = []
    for p in relevant:
        d = _parse(p.get("created"))
        if d:
            ages.append(max((now - d).total_seconds() / 86400, 0))
    if not ages:
        return {"n_dated": 0}
    n = len(ages)
    return {
        "n_dated": n,
        "median_age_days": round(statistics.median(ages), 1),
        "pct_last_7d": round(100 * sum(a <= 7 for a in ages) / n, 1),
        "pct_last_30d": round(100 * sum(a <= 30 for a in ages) / n, 1),
        "newest_age_days": round(min(ages), 1),
    }


# --------------------------------------------------------------------- main stats
def compute_stats(
    postings: list[dict],
    extractions: dict[str, dict],
    query_log: list[dict],
    plan: dict,
    currency: str,
    *,
    failed_batch_postings: int = 0,
    now: datetime | None = None,
) -> dict[str, Any]:
    now = now or datetime.now(timezone.utc)
    by_id = {p["id"]: p for p in postings}
    relevant = [by_id[i] for i, e in extractions.items() if e.get("relevant") and i in by_id]
    n_rel = len(relevant)
    n_unclassified = len(postings) - len(extractions)

    # employers
    emp_posts: dict[str, list[str]] = defaultdict(list)
    emp_names: dict[str, Counter] = defaultdict(Counter)
    for p in relevant:
        if p["company"].lower() in {"", "unknown"}:
            continue
        k = employer_key(p["company"])
        emp_posts[k].append(p["id"])
        emp_names[k][p["company"]] += 1
    top_emp = sorted(emp_posts.items(), key=lambda kv: -len(kv[1]))[:8]
    employers = [
        {"name": emp_names[k].most_common(1)[0][0], "postings": len(v),
         "share_pct": round(100 * len(v) / n_rel, 1), "posting_ids": v[:5]}
        for k, v in top_emp
    ]

    # skills
    per_posting = {p["id"]: extractions[p["id"]].get("skills", []) for p in relevant}
    skill_counts, skill_ids = merge_skills(per_posting)
    top_skills = [
        {"skill": s, "postings": c, "share_pct": round(100 * c / n_rel, 1), "posting_ids": sorted(skill_ids[s])[:5]}
        for s, c in sorted(skill_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:15]
    ]

    # titles
    title_ctr: Counter = Counter()
    for p in relevant:
        t = (extractions[p["id"]].get("title") or "").strip()
        if t:
            title_ctr[t.title() if t.islower() else t] += 1
    titles = [{"title": t, "postings": c} for t, c in title_ctr.most_common(8)]

    primary_total = max((q.get("total_matching", 0) for q in query_log if not q.get("error")), default=0)
    comp = salary_stats(relevant, currency)
    return {
        "currency": currency,
        "country": plan.get("country", ""),
        "demand": {
            "postings_fetched_unique": len(postings),
            "relevant": n_rel,
            "irrelevant": len(extractions) - n_rel,
            "unclassified": n_unclassified,
            "api_reported_matches_largest_query": primary_total,
            "distinct_employers": len(emp_posts),
            **recency_stats(relevant, now),
            "relevant_posting_ids": [p["id"] for p in sorted(relevant, key=lambda x: x.get("created") or "", reverse=True)][:5],
        },
        "employers": {
            "top": employers,
            "top5_share_pct": round(100 * sum(len(v) for _, v in top_emp[:5]) / n_rel, 1) if n_rel else 0.0,
        },
        "compensation": comp,
        "skills": {"top": top_skills, "distinct": len(skill_counts)},
        "titles": {"top": titles},
        "quality": {
            "avg_description_chars": round(statistics.mean(len(p.get("description", "")) for p in postings)) if postings else 0,
            "snippet_limited": bool(postings) and statistics.mean(len(p.get("description", "")) for p in postings) < 1000,
            "failed_batch_postings": failed_batch_postings,
            "unclassified_pct": round(100 * n_unclassified / len(postings), 1) if postings else 0.0,
            "capped_at_medium": failed_batch_postings > 0 or (postings and n_unclassified / len(postings) > 0.2),
        },
    }


# --------------------------------------------------------------------- facts & confidence
def _fmt(v: float, cur: str) -> str:
    return f"{cur} {v:,.0f}"


def build_facts(stats: dict[str, Any]) -> list[dict[str, Any]]:
    """Every claim the brief may make, with its supporting numbers and evidence ids."""
    d, e, c, s = stats["demand"], stats["employers"], stats["compensation"], stats["skills"]
    cur = stats["currency"]
    n = d["relevant"]
    facts: list[dict[str, Any]] = []

    vol = (f"{n} relevant postings were analysed (from {d['postings_fetched_unique']} unique postings fetched); "
           f"Adzuna reports about {d['api_reported_matches_largest_query']} postings matching the broadest query.")
    facts.append(dict(id="demand_volume", category="demand", kind="count", statement=vol, count=n, base=n,
                      numbers=[n, d["postings_fetched_unique"], d["api_reported_matches_largest_query"]],
                      evidence_ids=d["relevant_posting_ids"]))

    if d.get("n_dated"):
        txt = (f"{d['pct_last_7d']}% of postings were published in the last 7 days and {d['pct_last_30d']}% in the last 30; "
               f"the median posting is {d['median_age_days']} days old.")
        facts.append(dict(id="recency", category="recency", kind="count", statement=txt, count=d["n_dated"], base=n,
                          numbers=[d["pct_last_7d"], d["pct_last_30d"], d["median_age_days"], 7, 30],
                          evidence_ids=d["relevant_posting_ids"]))

    if e["top"]:
        names = ", ".join(f"{x['name']} ({x['postings']})" for x in e["top"][:3])
        txt = (f"The most active employers are {names}; the top five account for {e['top5_share_pct']}% of postings "
               f"across {d['distinct_employers']} distinct employers.")
        nums = [x["postings"] for x in e["top"][:3]] + [e["top5_share_pct"], d["distinct_employers"]]
        facts.append(dict(id="employers", category="employers", kind="count", statement=txt,
                          count=sum(x["postings"] for x in e["top"][:3]), base=n, numbers=nums,
                          evidence_ids=e["top"][0]["posting_ids"]))

    facts.append(dict(id="pay_disclosure", category="compensation", kind="count",
                      statement=(f"{c['postings_disclosing']} of {n} relevant postings ({c['disclosure_pct']}%) state a salary; "
                                 f"Adzuna-predicted salaries are excluded ({c['predicted_excluded']} postings)."),
                      count=c["postings_disclosing"], base=n,
                      numbers=[c["postings_disclosing"], n, c["disclosure_pct"], c["predicted_excluded"]],
                      evidence_ids=c["pay_posting_ids"][:5]))

    if c.get("median"):
        txt = (f"The median advertised salary is {_fmt(c['median'], cur)} per year (middle 50%: "
               f"{_fmt(c['p25'], cur)} to {_fmt(c['p75'], cur)}), based on {c['postings_disclosing']} postings that disclose pay.")
        facts.append(dict(id="pay_range", category="compensation", kind="pay", statement=txt,
                          count=c["postings_disclosing"], base=c["postings_disclosing"],
                          numbers=[c["median"], c["p25"], c["p75"], c["postings_disclosing"], c["min"], c["max"]],
                          spread_ratio=c.get("spread_ratio"), evidence_ids=c["pay_posting_ids"][:5]))

    for i, sk in enumerate(s["top"][:6], start=1):
        txt = f"{sk['skill']} is requested in {sk['postings']} of {n} relevant postings ({sk['share_pct']}%)."
        facts.append(dict(id=f"skill_{i}", category="skills", kind="skill", statement=txt, count=sk["postings"], base=n,
                          numbers=[sk["postings"], n, sk["share_pct"]], evidence_ids=sk["posting_ids"]))
    return facts


def confidence_for(fact: dict[str, Any], capped: bool = False) -> str:
    kind, n, k = fact["kind"], fact["base"], fact["count"]
    if kind == "pay":
        spread = fact.get("spread_ratio")
        if k >= 30 and spread is not None and spread <= 0.5:
            level = "High"
        elif k >= 10:
            level = "Medium"
        else:
            level = "Low"
    elif kind == "skill":
        level = "High" if n >= 30 and k >= 10 else "Medium" if n >= 10 and k >= 3 else "Low"
    else:  # count-type
        level = "High" if n >= 30 else "Medium" if n >= 10 else "Low"
    if capped and level == "High":
        level = "Medium"
    return level


# --------------------------------------------------------------------- number checking
_NUM = re.compile(r"\d[\d,]*\.?\d*")


def allowed_numbers(facts: list[dict[str, Any]]) -> set[float]:
    out: set[float] = set()
    for f in facts:
        out.update(float(x) for x in f["numbers"] if x is not None)
    return out


def unsupported_numbers(text: str, allowed: set[float]) -> list[str]:
    """Numbers in `text` that cannot be traced to the supplied facts (tolerant to rounding/units)."""
    bad = []
    scaled = set()
    for a in allowed:
        for div in (1, 1e3, 1e5, 1e6, 1e7):
            scaled.add(a / div)
    for m in _NUM.findall(text):
        raw = m.rstrip(".,")
        try:
            v = float(raw.replace(",", ""))
        except ValueError:
            continue
        if v <= 10 or 1990 <= v <= 2100:
            continue  # tiny counts ("top 3") and years are fine
        if not any(abs(v - s) <= max(0.011 * abs(s), 0.06) for s in scaled):
            bad.append(raw)
    return bad