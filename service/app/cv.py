"""CV handling (M2): split the CV into chunks, extract a structured profile, embed, store."""
from __future__ import annotations

import re
from datetime import date

from .ollama import OllamaClient
from .schemas import CVStructured

MAX_CHUNK_CHARS = 900

PROFILE_PROMPT = """You extract a structured profile from a CV.
Rules:
- Use ONLY facts written in the CV. If something is not stated, use null or an empty list.
- Never invent employers, dates, skills, degrees or numbers.
- full_name and location: usually the first lines of the CV.
- skills: one entry per individual skill or technology ("Python", "FastAPI"), never a whole line or a category name. Include every skill the CV lists.
- roles: jobs and internships only. title is the job title, company the employer, period the dates exactly as written. Never list a project as a role.
- projects: every project in the CV. period is the dates exactly as written or null; status is a note such as "in development" or "university project", or null.
- highlights: the bullet points under that role or project, copied without adding anything.
- years_experience: use null; it is calculated from the role dates afterwards.
- languages: human languages only, not programming languages.
- target_roles: only roles the CV itself says the person is looking for, otherwise an empty list.
Return JSON only."""


def split_cv(text: str) -> list[tuple[str, str]]:
    """Split a CV into (section, text) chunks.

    Markdown headings start a new section. Sections longer than MAX_CHUNK_CHARS are split at
    paragraph/bullet boundaries. Each chunk keeps its section name, because embedding
    "Skills: Python, SQL" is more useful than embedding a bare list.
    """
    sections: list[tuple[str, list[str]]] = [("header", [])]
    for line in text.splitlines():
        m = re.match(r"^\s{0,3}#{1,6}\s+(.*\S)\s*$", line)
        if m:
            sections.append((m.group(1).strip(), []))
        else:
            sections[-1][1].append(line)

    chunks: list[tuple[str, str]] = []
    for name, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        current = ""
        for block in re.split(r"\n\s*\n|\n(?=\s*[-*•] )", body):
            block = block.strip()
            if not block:
                continue
            if current and len(current) + len(block) + 1 > MAX_CHUNK_CHARS:
                chunks.append((name, current))
                current = ""
            # A single block longer than the limit is kept whole; embeddings cope with it.
            current = f"{current}\n{block}".strip()
        if current:
            chunks.append((name, current))
    return chunks


_MONTHS = {m: i for i, m in enumerate(
    ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), start=1)}
_DATE = re.compile(r"(?:\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+)?\b((?:19|20)\d{2})\b", re.IGNORECASE)
_ONGOING = re.compile(r"\b(present|now|current|today|ongoing)\b", re.IGNORECASE)


def _period_months(period: str | None, today: date) -> set[int]:
    """'July 2025 - September 2025' -> the calendar months it covers (year*12 + month-1).

    Month names are required: from bare years the length cannot be known, so nothing is counted.
    """
    dates = [(m, int(y)) for m, y in _DATE.findall(period or "")]
    if not dates or any(not m for m, _ in dates):
        return set()
    points = [y * 12 + _MONTHS[m.lower()] - 1 for m, y in dates]
    now = today.year * 12 + today.month - 1
    end = now if _ONGOING.search(period or "") else points[-1]
    return set(range(points[0], min(end, now) + 1))


def years_from_roles(profile: CVStructured, today: date | None = None) -> float | None:
    """Professional experience in years from role dates; overlapping months count once.

    Done in code because small models are unreliable at date arithmetic.
    """
    months: set[int] = set()
    for role in profile.roles:
        months |= _period_months(role.period, today or date.today())
    return round(len(months) / 12, 1) if months else None


def extract_profile(client: OllamaClient, cv_text: str) -> CVStructured:
    profile, _ = client.chat_validated(CVStructured, PROFILE_PROMPT, f"CV:\n\n{cv_text[:14000]}")
    profile.years_experience = years_from_roles(profile)
    # The same skill is often listed under two headings; keep the first mention.
    unique: dict[str, str] = {}
    for skill in profile.skills:
        unique.setdefault(skill.casefold(), skill)
    profile.skills = list(unique.values())
    return profile


def build_profile(client: OllamaClient, cv_text: str) -> tuple[CVStructured, list[tuple[str, str, list[float]]]]:
    """Structured profile + embedded chunks, ready to store."""
    structured = extract_profile(client, cv_text)
    chunks = split_cv(cv_text)
    if not chunks:
        raise ValueError("the CV text produced no chunks")
    embeddings = client.embed([f"{section}: {text}" for section, text in chunks], kind="document")
    return structured, [(s, t, e) for (s, t), e in zip(chunks, embeddings)]
