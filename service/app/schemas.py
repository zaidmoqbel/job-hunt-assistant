"""Pydantic models: the normalized job (SKILLS.md section 7), LLM outputs, and API bodies.

Pydantic does two jobs here: it validates data coming from the LLM (which can return
anything), and it generates the JSON schema we hand to Ollama so the model is forced to
produce the right shape.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

Source = Literal["linkedin", "akhtaboot", "indeed", "bayt", "opensooq", "manual"]


def _clean(value: object) -> object:
    """Strip strings; turn empty strings into None. Missing values are null, never guessed."""
    if isinstance(value, str):
        value = value.strip()
        return value or None
    return value


class NormalizedJob(BaseModel):
    source: Source
    source_job_id: str | None = None
    url: str | None = None
    title: str
    company: str | None = None
    location: str | None = None
    employment_type: str | None = None
    description: str = ""
    description_is_full: bool = False
    posted_at: datetime | None = None
    raw_email_id: str | None = None

    @field_validator("source_job_id", "url", "company", "location", "employment_type", "raw_email_id", mode="before")
    @classmethod
    def _strip_optional(cls, v: object) -> object:
        return _clean(v)

    @field_validator("title", mode="before")
    @classmethod
    def _strip_title(cls, v: object) -> object:
        return v.strip() if isinstance(v, str) else v

    @field_validator("description", mode="before")
    @classmethod
    def _desc(cls, v: object) -> object:
        return "" if v is None else v


# ---- LLM extraction (fallback parser for any email layout) ---------------------------

class ExtractedJob(BaseModel):
    """What we ask the LLM to pull out of an email or pasted text. Every field is optional
    except the title; the prompt says to use null instead of guessing."""

    title: str
    company: str | None = None
    location: str | None = None
    url: str | None = None
    employment_type: str | None = None
    description: str | None = None


class ExtractionResult(BaseModel):
    jobs: list[ExtractedJob] = Field(default_factory=list)


# ---- CV profile ---------------------------------------------------------------------

class Role(BaseModel):
    title: str
    company: str | None = None
    period: str | None = None
    highlights: list[str] = Field(default_factory=list)


class Education(BaseModel):
    degree: str
    school: str | None = None
    years: str | None = None


class Project(BaseModel):
    name: str
    period: str | None = None
    status: str | None = None  # e.g. "in development", "university project"
    highlights: list[str] = Field(default_factory=list)


class CVStructured(BaseModel):
    full_name: str | None = None
    location: str | None = None
    skills: list[str] = Field(default_factory=list)
    years_experience: float | None = None
    roles: list[Role] = Field(default_factory=list)
    projects: list[Project] = Field(default_factory=list)
    education: list[Education] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)
    target_roles: list[str] = Field(default_factory=list)


# ---- LLM judgement of one job against the CV -----------------------------------------

class LLMJudgement(BaseModel):
    """Field order matters: the model writes them in this order, so the score comes last and is
    based on the evidence it has just listed."""

    matched_skills: list[str] = Field(default_factory=list, max_length=15)  # the limit stops endless lists
    missing_skills: list[str] = Field(default_factory=list, max_length=15)
    seniority_fit: Literal["too_junior", "good", "stretch", "too_senior", "unknown"] = "unknown"
    location_ok: bool
    reasoning: str
    score: int = Field(ge=0, le=100)


class LetterPlan(BaseModel):
    """What the model decides for a cover letter: which CV facts to use. It writes no prose."""

    fact_numbers: list[int] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)


# ---- API bodies ---------------------------------------------------------------------

class EmailIn(BaseModel):
    """An alert email, as n8n's Gmail node hands it over."""

    id: str | None = None
    sender: str | None = None
    subject: str | None = None
    body_text: str | None = None
    body_html: str | None = None
    received_at: datetime | None = None


class PasteIn(BaseModel):
    text: str = Field(min_length=20)
    url: str | None = None


class CVIn(BaseModel):
    text: str = Field(min_length=50)


class FeedbackIn(BaseModel):
    job_id: str
    action: Literal["apply", "skip", "save", "draft"]
