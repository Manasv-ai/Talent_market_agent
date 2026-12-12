"""Deterministic skill scan: whole-word matches of a fixed list of well-known skills in a posting's own text.

Why it exists: Gemini reads each ad and extracts skills, but it is conservative on short snippets and may
miss obvious ones. This scan is a *recall booster*: its results are unioned with the model's. Because it is
plain pattern matching, every skill it adds can be traced to a literal string in the posting.

Precision rules
- Whole-word matching, so "Java" never matches "JavaScript" and "SQL" never matches "PostgreSQL".
- Ambiguous English words are NOT scanned by their bare name: "Go" (golang only), "R" (R programming / RStudio),
  "Excel" (Microsoft/MS/Advanced Excel only), "Spark" (Apache Spark only), "Spring" (Spring Boot only).
- Words that are also ordinary English ("React to change", "Rust", "Ruby", "Flask") are matched case-sensitively.
"""
from __future__ import annotations

import re

# canonical name -> (aliases, case_sensitive)
LEXICON: dict[str, tuple[list[str], bool]] = {
    # languages
    "Python": (["python", "python3"], False), "Java": (["java"], False), "JavaScript": (["javascript"], False),
    "TypeScript": (["typescript"], False), "C++": (["c++"], False), "C#": (["c#"], False),
    "Go": (["golang"], False), "Rust": (["Rust"], True), "Ruby": (["Ruby"], True), "PHP": (["php"], False),
    "Kotlin": (["kotlin"], False), "Scala": (["Scala"], True), "R": (["r programming", "r language", "rstudio"], False),
    "MATLAB": (["matlab"], False), "SAS": (["SAS"], True), "Perl": (["perl"], False), "Bash": (["Bash"], True),
    "PowerShell": (["powershell"], False), "HTML": (["html", "html5"], False), "CSS": (["css", "css3"], False),
    # data & databases
    "SQL": (["sql"], False), "NoSQL": (["nosql"], False), "PostgreSQL": (["postgresql", "postgres"], False),
    "MySQL": (["mysql"], False), "SQL Server": (["sql server", "mssql", "t-sql"], False),
    "Oracle": (["oracle database", "oracle db"], False), "MongoDB": (["mongodb"], False), "Redis": (["redis"], False),
    "Cassandra": (["Cassandra"], True), "Elasticsearch": (["elasticsearch"], False), "Snowflake": (["Snowflake"], True),
    "BigQuery": (["bigquery"], False), "Redshift": (["redshift"], False), "Databricks": (["databricks"], False),
    "Spark": (["apache spark", "spark sql", "spark streaming"], False), "PySpark": (["pyspark"], False),
    "Hadoop": (["hadoop"], False), "Kafka": (["kafka"], False), "Airflow": (["airflow"], False), "dbt": (["dbt"], False),
    "ETL": (["etl"], False),
    # BI & analysis
    "Tableau": (["tableau"], False), "Power BI": (["power bi", "powerbi"], False), "Looker": (["looker"], False),
    "Qlik": (["qlik", "qlikview", "qlik sense"], False),
    "Excel": (["microsoft excel", "ms excel", "advanced excel", "excel vba", "excel macros"], False),
    "Pandas": (["pandas"], False), "NumPy": (["numpy"], False), "A/B Testing": (["a/b testing", "a/b tests", "ab testing"], False),
    # cloud & devops
    "AWS": (["aws", "amazon web services"], False), "Azure": (["azure"], False),
    "Google Cloud": (["gcp", "google cloud"], False), "Docker": (["docker"], False),
    "Kubernetes": (["kubernetes", "k8s"], False), "Terraform": (["terraform"], False), "Ansible": (["ansible"], False),
    "Jenkins": (["jenkins"], False), "CI/CD": (["ci/cd", "ci-cd", "continuous integration"], False),
    "Git": (["Git"], True), "GitHub": (["github"], False), "GitLab": (["gitlab"], False),
    "Linux": (["linux"], False), "Unix": (["unix"], False),
    # frameworks & architecture
    "React": (["React", "ReactJS", "React.js"], True), "Angular": (["angular", "angularjs"], False),
    "Vue.js": (["vue.js", "vuejs"], False), "Node.js": (["node.js", "nodejs"], False), "Django": (["django"], False),
    "Flask": (["Flask"], True), "FastAPI": (["fastapi"], False), "Spring Boot": (["spring boot", "spring framework"], False),
    ".NET": ([".net", "dotnet"], False), "ASP.NET": (["asp.net"], False), "Ruby on Rails": (["ruby on rails", "Rails"], True),
    "Next.js": (["next.js", "nextjs"], False), "GraphQL": (["graphql"], False),
    "REST APIs": (["rest api", "rest apis", "restful", "restful api", "restful apis"], False),
    "Microservices": (["microservices", "microservice"], False),
    # ML / AI
    "Machine Learning": (["machine learning"], False), "Deep Learning": (["deep learning"], False),
    "TensorFlow": (["tensorflow"], False), "PyTorch": (["pytorch"], False),
    "scikit-learn": (["scikit-learn", "sklearn"], False), "NLP": (["nlp", "natural language processing"], False),
    "LLM": (["llm", "llms", "large language model", "large language models"], False),
    "Generative AI": (["generative ai", "genai", "gen ai"], False),
    # ways of working & tools
    "Agile": (["agile"], False), "Scrum": (["scrum"], False), "Jira": (["jira"], False),
    "Salesforce": (["salesforce"], False), "SAP": (["SAP"], True), "Selenium": (["selenium"], False),
}


def _compile(alias: str, case_sensitive: bool) -> re.Pattern:
    guard_l, guard_r = r"(?<![A-Za-z0-9_])", r"(?![A-Za-z0-9_])"
    return re.compile(guard_l + re.escape(alias) + guard_r, 0 if case_sensitive else re.IGNORECASE)


_PATTERNS: list[tuple[str, re.Pattern]] = [
    (name, _compile(a, cs)) for name, (aliases, cs) in LEXICON.items() for a in aliases
]


def scan_skills(text: str) -> list[str]:
    """Canonical skill names found in `text` (each at most once, in lexicon order)."""
    found: list[str] = []
    for name, pat in _PATTERNS:
        if name not in found and pat.search(text or ""):
            found.append(name)
    return found