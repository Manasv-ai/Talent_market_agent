from app import analysis as A
from app.text_utils import strip_html, title_matches, strip_seniority


def test_skill_variants_merge_and_count_once_per_posting():
    counts, ids = A.merge_skills({
        "a": ["Postgres", "Python", "SQL", "SQL"],
        "b": ["PostgreSQL", "python3", "Node.js"],
        "c": ["NodeJS", "node js", "Power BI", "PowerBI"],
    })
    assert counts["PostgreSQL"] == 2 and counts["Python"] == 2
    assert counts["Node.js"] == 2 and counts["SQL"] == 1
    assert counts["Power BI"] == 1                 # 'Power BI' + 'PowerBI' in one posting counted once


def test_salary_rules():
    assert A.posting_salary({"salary_min": 900_000, "salary_max": 1_100_000}) == (1_000_000, "disclosed")
    assert A.posting_salary({"salary_min": 25, "salary_max": 35}) == (30 * 2080, "converted_hourly")
    assert A.posting_salary({"salary_min": 50_000, "salary_max": 60_000, "salary_is_predicted": True}) == (None, "predicted")
    assert A.posting_salary({"salary_min": None, "salary_max": None}) == (None, "none")
    assert A.posting_salary({"salary_min": 0, "salary_max": 0}) == (None, "none")
    assert A.posting_salary({"salary_min": 70_000, "salary_max": None}) == (70_000, "disclosed")


def test_salary_stats_drop_outliers_and_report_disclosure():
    posts = [{"id": str(i), "salary_min": 100_000 + i * 1000, "salary_max": 100_000 + i * 1000} for i in range(10)]
    posts.append({"id": "bad", "salary_min": 90_000_000, "salary_max": 90_000_000})       # typo'd salary
    posts.append({"id": "none", "salary_min": None, "salary_max": None})
    st = A.salary_stats(posts, "INR")
    assert st["outliers_excluded"] == 1 and st["postings_disclosing"] == 10
    assert st["disclosure_pct"] == round(100 * 10 / 12, 1)
    assert 100_000 <= st["p25"] <= st["median"] <= st["p75"] <= 110_000


def test_percentile_interpolation():
    assert A.percentile([1, 2, 3, 4, 5], 50) == 3
    assert A.percentile([10, 20], 25) == 12.5


def test_confidence_thresholds():
    f = lambda kind, base, count, spread=None: dict(kind=kind, base=base, count=count, spread_ratio=spread)  # noqa: E731
    assert A.confidence_for(f("count", 30, 30)) == "High"
    assert A.confidence_for(f("count", 29, 29)) == "Medium"
    assert A.confidence_for(f("count", 9, 9)) == "Low"
    assert A.confidence_for(f("pay", 30, 30, 0.4)) == "High"
    assert A.confidence_for(f("pay", 30, 30, 0.9)) == "Medium"      # wide spread = mixed evidence
    assert A.confidence_for(f("pay", 9, 9, 0.1)) == "Low"
    assert A.confidence_for(f("skill", 100, 40)) == "High"
    assert A.confidence_for(f("skill", 100, 2)) == "Low"
    assert A.confidence_for(f("count", 100, 100), capped=True) == "Medium"


def test_unsupported_numbers_detection():
    allowed = {1_390_000.0, 34.0, 45.5}
    assert A.unsupported_numbers("Median is INR 1,390,000 across 34 postings (45.5%).", allowed) == []
    assert A.unsupported_numbers("About 13.9 lakh", {1_390_000.0}) == []          # unit-scaled is OK
    assert A.unsupported_numbers("Pay is 2,500,000 and 77 postings", allowed) == ["2,500,000", "77"]
    assert A.unsupported_numbers("Top 3 employers in 2026", allowed) == []         # tiny ints and years are fine


def test_text_helpers():
    assert strip_html("<strong>Data</strong> Analyst &amp; BI") == "Data Analyst & BI"
    assert title_matches("Senior Data Analysts - BI", ["Data Analyst"])
    assert not title_matches("Data Engineer", ["Data Analyst"])
    assert strip_seniority("Senior Data Analyst") == "Data Analyst"
