"""On-demand outputs (M5): the "why you match / what's missing" summary and a cover letter.

The summary is plain formatting of what scoring already stored (no extra LLM call, so it
cannot hallucinate). The letter is written by the LLM from the structured profile ONLY,
then checked for numbers that appear in neither the profile nor the job text.
"""
from __future__ import annotations

import json
import re

from .ollama import OllamaClient
from .scoring import job_text

LETTER_PROMPT = """You write a short cover letter (150 to 220 words) for a job application.
Strict rules:
- Use ONLY facts from the candidate profile JSON. Do not invent employers, projects, tools, degrees, dates, numbers or achievements.
- If the job asks for something the profile does not show, never imply any experience with it (not "still gaining experience in" or "familiar with"). Leave it out, or say plainly that the candidate has not used it yet and wants to learn it.
- Introduce each project by its name ("In my project MyApp, I built ...") and each job by its employer. Describe them as the profile does. Do not say when, where or why something was done (for example "during my studies") unless the profile says so, and do not call unfinished projects finished.
- Do not add general claims about habits or experience that no profile entry supports.
- Mention the company and role from the job posting. Be specific, plain and honest. No flattery clichés.
- Write in English. Start with "Dear Hiring Team,". End with "Kind regards," and the candidate's full name from the profile (omit the name if the profile has none).
- Output only the letter text."""

_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


def unsupported_numbers(letter: str, *sources: str) -> list[str]:
    """Numbers in the letter that appear in none of the sources (profile JSON, job text)."""
    allowed = set(_NUMBER.findall(" ".join(sources)))
    return sorted({n for n in _NUMBER.findall(letter) if n not in allowed})


# The model likes to place projects "during my studies" even when the CV does not say so.
_TIMING = re.compile(
    r"\b(?:during|throughout|as part of) my (?:studies|degree|time at university|university years|coursework|education)\b"
    r"|\bwhile (?:studying|at university)\b", re.IGNORECASE)


def unsupported_phrases(letter: str, *sources: str) -> list[str]:
    """'During my studies' style claims that no source makes."""
    known = " ".join(sources).casefold()
    return sorted({m.casefold() for m in _TIMING.findall(letter) if m.casefold() not in known})


_NAME = re.compile(r"\b[A-Z][A-Za-z0-9]*[+#]*")
_DENIAL = re.compile(r"\b(?:not|no|never)\b|n[’']t\b", re.IGNORECASE)


def unsupported_tools(letter: str, profile_json: str, job: dict) -> list[str]:
    """Capitalised names (tools, mostly) that the posting asks for, the CV lacks and the letter uses.

    Catches "I am still gaining experience with Docker". A sentence that openly says the candidate
    has NOT used the tool is fine. The job's own title, company and location are never flagged.
    """
    header = " ".join(str(job.get(k) or "") for k in ("title", "company", "location"))
    known = {w.casefold() for w in re.findall(r"\w+[+#]*", f"{profile_json} {header}")}
    gaps = {w for w in _NAME.findall(job.get("description") or "") if w.casefold() not in known}
    used: set[str] = set()
    for sentence in re.split(r"(?<=[.!?])\s+", letter):
        if not _DENIAL.search(sentence):
            used |= gaps & set(_NAME.findall(sentence))
    return sorted(used)


def format_summary(job: dict, score: dict | None) -> str:
    """Plain-text "why you match / what's missing" from a stored score."""
    if score is None:
        return f"{job['title']}: this job has not been scored yet."
    matched = ", ".join(score["matched_skills"]) or "none identified"
    missing = ", ".join(score["missing_skills"]) or "none identified"
    lines = [
        f"{job['title']} at {job.get('company') or 'unknown company'}",
        f"Score: {score['final_score']:.0f}/100 (confidence: {score['confidence']})",
        f"Why you match: {matched}",
        f"What's missing: {missing}",
    ]
    if score.get("seniority_fit"):
        lines.append(f"Seniority fit: {score['seniority_fit']}")
    if score.get("reasoning"):
        lines.append(f"Reasoning: {score['reasoning']}")
    if not job.get("description_is_full"):
        lines.append("Note: only an email snippet was available, so this is a cautious estimate.")
    return "\n".join(lines)


def draft_cover_letter(client: OllamaClient, profile: dict, job: dict) -> dict:
    """Returns {"letter": str, "warnings": [str]}. Retries once if unsupported numbers, phrases or tools are found."""
    profile_json = json.dumps(profile, ensure_ascii=False)
    posting = job_text(job, limit=3000)
    user = f"CANDIDATE PROFILE (JSON):\n{profile_json}\n\nJOB POSTING:\n{posting}"
    letter = client.chat_text(LETTER_PROMPT, user)

    def problems(text: str) -> list[str]:
        return [f"number not found in your CV or the posting: {n}"
                for n in unsupported_numbers(text, profile_json, posting)] + [
                f"your CV does not say this: {p}" for p in unsupported_phrases(text, profile_json, posting)] + [
                f"implies experience with {t}, which is not in your CV" for t in unsupported_tools(text, profile_json, job)]

    warnings = problems(letter)
    if warnings:
        retry = user + "\n\nYour previous draft had these problems:\n- " + "\n- ".join(warnings) + "\nWrite the letter again without them."
        letter = client.chat_text(LETTER_PROMPT, retry)
        warnings = problems(letter)
    return {"letter": letter, "warnings": warnings}
