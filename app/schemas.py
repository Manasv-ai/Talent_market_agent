"""Pydantic models.

Two groups:
1. *LLM output models* – what Gemini must return (structured output). Kept flat and fully
   required because Gemini's schema support is strictest with optional / nested-union fields.
2. *Public models* – the JSON the API accepts and returns (the market brief and envelope).
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

WorkMode = Literal["any", "remote", "onsite", "hybrid"]
Confidence = Literal["High", "Medium", "Low"]
OutlookRating = Literal["Favourable", "Competitive", "Hard to fill"]


# ============================================================ API input
class HiringRequestIn(BaseModel):
    role: str = Field(min_length=2, max_length=120)
    location: str = Field(min_length=2, max_length=120)
    country: str = Field("", max_length=2, description="Optional Adzuna country code, e.g. 'in', 'us'.")
    seniority: str = Field("", max_length=40)
    work_mode: WorkMode = "any"
    currency: str = Field("", max_length=3)
    notes: str = Field("", max_length=500)
    require_plan_approval: bool = Field(False, description="Pause so the user can approve/edit the search plan.")

    @field_validator("role", "location", "seniority", "notes", "country", "currency", mode="before")
    @classmethod
    def _strip(cls, v):
        return v.strip() if isinstance(v, str) else v


class PlanEdit(BaseModel):
    """What the user may change when approving the search plan (all optional)."""
    title_variants: list[str] | None = Field(None, min_length=1, max_length=6)
    location: str | None = Field(None, min_length=2, max_length=120)
    max_days_old: int | None = Field(None, ge=1, le=365)
    target_postings: int | None = Field(None, ge=10, le=1000)
    distance_km: int | None = Field(None, ge=0, le=200)


class ResumeIn(BaseModel):
    """Body for resuming a paused run. Which field applies depends on the pause."""
    answers: list[str] | None = Field(None, max_length=3)   # clarifying pause
    approve_plan: bool | None = None                         # plan-approval pause
    plan_edits: PlanEdit | None = None


# ============================================================ LLM output models
class ClarifyingQuestion(BaseModel):
    question: str = Field(description="One short, specific question for the user.")
    options: list[str] = Field(description="2-4 likely answers shown as buttons; may be empty if open-ended.")


class RequestAssessment(BaseModel):
    is_clear: bool = Field(description="True if a useful search can run without asking anything more.")
    role: str = Field(description="Cleaned-up job title / occupation, e.g. 'Data Analyst'.")
    location: str = Field(description="Cleaned-up location, e.g. 'Bengaluru' or 'Texas (statewide)'.")
    country_code: str = Field(description="Adzuna country code for the location, or '' if it cannot be determined.")
    seniority: str = Field(description="Seniority if stated or answered, else ''.")
    work_mode: WorkMode
    questions: list[ClarifyingQuestion] = Field(description="1-3 questions when is_clear is false, else an empty list.")
    assumptions: list[str] = Field(description="Interpretations you applied without asking. Empty if none.")


class SearchPlanOut(BaseModel):
    title_variants: list[str] = Field(description="1-5 job-title variants/synonyms to search, most specific first.")
    exclude_keywords: list[str] = Field(description="Words that signal an irrelevant posting (e.g. 'intern'); may be empty.")
    max_days_old: int = Field(description="Only postings newer than this many days (typically 30-90).")
    distance_km: int = Field(description="Search radius in km around the location; 0 for the default.")
    target_postings: int = Field(description="How many unique postings to collect (typically 100).")
    rationale: str = Field(description="One sentence explaining the plan.")


class ExtraTitles(BaseModel):
    titles: list[str] = Field(description="Up to 4 additional job titles that mean the same or a very close role.")


class PostingExtraction(BaseModel):
    idx: int = Field(description="The index shown next to the posting in the input.")
    relevant: bool = Field(description="True if the posting is genuinely for the target role.")
    title: str = Field(description="Short canonical job title, e.g. 'Data Analyst'. Empty if not relevant.")
    skills: list[str] = Field(description="Distinct hard skills/tools/technologies/certifications named in the posting.")


class BatchAnalysis(BaseModel):
    items: list[PostingExtraction]


class InsightDraft(BaseModel):
    fact_id: str = Field(description="The id of the fact this insight is about.")
    text: str = Field(description="One sentence. Use only numbers present in that fact.")


class BriefDraft(BaseModel):
    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    insights: list[InsightDraft]
    suggested_title: str = Field(description="Must be one of the candidate titles provided.")
    outlook: OutlookRating
    outlook_reason: str = Field(description="One line justifying the rating from the signals provided.")


# ============================================================ Public output models
class EvidencePosting(BaseModel):
    id: str
    title: str
    company: str
    url: str | None = None


class Insight(BaseModel):
    id: str
    category: Literal["demand", "recency", "employers", "compensation", "skills"]
    text: str
    confidence: Confidence
    postings_count: int = Field(description="Postings that directly support this finding.")
    postings_base: int = Field(description="Postings examined for this finding (the denominator).")
    evidence: list[EvidencePosting]


class SalaryBand(BaseModel):
    currency: str
    period: Literal["annual"] = "annual"
    low: float = Field(description="25th percentile of advertised salaries.")
    median: float
    high: float = Field(description="75th percentile of advertised salaries.")
    based_on_postings: int
    confidence: Confidence


class SkillStat(BaseModel):
    skill: str
    postings_count: int
    share_pct: float


class Recommendations(BaseModel):
    suggested_title: str
    salary_band: SalaryBand | None
    top_skills: list[SkillStat]


class HiringOutlook(BaseModel):
    rating: OutlookRating
    reason: str
    confidence: Confidence


class RunNotes(BaseModel):
    questions_asked: list[dict[str, str]]
    assumptions: list[str]
    searches: list[dict]
    postings_fetched_unique: int
    postings_analysed_relevant: int
    postings_excluded_irrelevant: int
    postings_unclassified: int
    search_attempts: int
    broadening_steps: list[str]
    analysis_batches: dict[str, int]
    salary_notes: list[str]
    warnings: list[str]
    models: dict


class MarketBrief(BaseModel):
    meta: dict
    request: dict
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    market_data: dict
    run_notes: RunNotes