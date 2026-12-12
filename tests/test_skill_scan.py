from app.skill_scan import scan_skills


def test_whole_word_matching_does_not_confuse_related_names():
    assert scan_skills("We use JavaScript and TypeScript") == ["JavaScript", "TypeScript"]
    assert "Java" not in scan_skills("Strong JavaScript skills")
    assert "Java" in scan_skills("Strong Java skills")
    s = scan_skills("Experience with PostgreSQL and NoSQL stores")
    assert "PostgreSQL" in s and "NoSQL" in s and "SQL" not in s


def test_symbol_skills_and_spelling_variants():
    s = scan_skills("C++, C# and .NET; Node.js APIs; CI/CD pipelines; Power BI or PowerBI; k8s")
    for expected in ("C++", "C#", ".NET", "Node.js", "CI/CD", "Power BI", "Kubernetes"):
        assert expected in s
    assert "Java" not in s and "C" not in s


def test_ambiguous_english_words_are_not_matched():
    text = "You will excel in a fast-paced role, go the extra mile, react quickly, spring into action, and spark ideas. R&D team."
    assert scan_skills(text) == []


def test_ambiguous_names_need_their_specific_form():
    s = scan_skills("Advanced Excel, R programming, Apache Spark, Spring Boot, golang, React")
    for expected in ("Excel", "R", "Spark", "Spring Boot", "Go", "React"):
        assert expected in s


def test_case_rules():
    assert "Python" in scan_skills("PYTHON and python")
    assert "React" not in scan_skills("Candidates must react to change")
    assert "Rust" not in scan_skills("A rust-free warehouse") and "Rust" in scan_skills("Systems work in Rust")


def test_each_skill_returned_once():
    assert scan_skills("SQL SQL sql").count("SQL") == 1