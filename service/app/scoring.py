"""Scoring (M3): hard filters -> embedding similarity -> LLM judgement -> weighted final score.

The maths lives in small pure functions (easy to test and to tune against the eval set);
`score_job` just wires them together.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

import psycopg

from . import db
from .config import Settings
from .normalize import hard_filter
from .ollama import LLMOutputError, OllamaClient
from .schemas import LLMJudgement, NormalizedJob

log = logging.getLogger("jobhunt.scoring")

PROMPT_VERSION = "judge-v5"

# Cosine similarity of nomic-embed-text between a CV chunk and a job text typically lands
# in a narrow band. These two numbers stretch that band to 0-100. Measured 2026-12-27 on the
# real CV with 18 invented postings: unrelated jobs 0.60-0.68, good matches 0.69-0.77.
# Re-check them once the eval (M6) has real labels.
SIM_LOW = 0.60
SIM_HIGH = 0.80

JUDGE_PROMPT = """You are a careful recruiter matching ONE job posting against ONE candidate profile.
The candidate is a recent graduate looking for junior roles in Amman, Jordan.

Work through the requirements the JOB states, one by one, and put each in exactly one list:
- matched_skills: the job asks for it AND the profile shows it (in skills, roles, projects, education or languages).
- missing_skills: the job asks for it and the profile does not show it.
Never list a candidate skill that the job does not ask for.

Then fill in:
- seniority_fit, the level of the JOB compared with the candidate: "good" = suits a graduate or junior; "stretch" = asks for somewhat more experience; "too_senior" = asks for far more experience than the candidate has; "too_junior" = far below the candidate's level; "unknown" = cannot tell.
- location_ok: true if the job is in Amman, Jordan or the location is not stated; false if clearly elsewhere.
- reasoning: two or three plain sentences. Use only information given. Do not invent facts about either side.
- If the job text is only a short snippet, say so in the reasoning and keep the score cautious.
- score, from 0 to 100, judged on the main work of the job and not only on shared keywords:
  80-100 = the main work is what the candidate does, should apply; 60-79 = good match with a few gaps;
  40-59 = partial match, the main work is related but different; 0-39 = poor match, a different profession or far too senior.
Return JSON only."""


def embedding_to_score(sim: float | None) -> float:
    """Map a cosine similarity to 0-100 (clamped)."""
    if sim is None:
        return 0.0
    return max(0.0, min(100.0, (sim - SIM_LOW) / (SIM_HIGH - SIM_LOW) * 100.0))


def final_score(
    sim: float | None,
    llm_score: int | None,
    *,
    complete: bool,
    w_emb: float,
    w_llm: float,
    snippet_penalty: float,
) -> tuple[float, str]:
    """Combine the two signals. Returns (score 0-100, confidence 'normal'|'low')."""
    emb = embedding_to_score(sim)
    if llm_score is None:
        # The LLM never produced valid JSON: fall back to embeddings alone, discounted.
        return round(emb * 0.6, 1), "low"
    total = w_emb + w_llm
    score = (w_emb * emb + w_llm * llm_score) / total if total else float(llm_score)
    if not complete:
        score *= snippet_penalty
    return round(score, 1), ("normal" if complete else "low")


def job_text(job: NormalizedJob | dict, limit: int = 3500) -> str:
    """The text we embed and judge: title, company, location, then the description."""
    get = job.get if isinstance(job, dict) else lambda k, d=None: getattr(job, k, d)
    head = f"{get('title')} at {get('company') or 'unknown company'} ({get('location') or 'unknown location'})"
    return f"{head}\n\n{(get('description') or '')[:limit]}".strip()


_WORD = re.compile(r"[^\W_]+[+#]*")
_GENERIC = {"and", "the", "with", "for", "skills", "skill", "experience", "knowledge", "basic", "tools", "js",
            "workplace", "hybrid", "remote", "on", "site", "in", "of", "to", "a", "an", "or",
            "software", "engineer", "engineering", "developer", "development"}


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.casefold()) if w not in _GENERIC}


def _same_word(a: str, b: str) -> bool:
    """Equal, or the same stem with a short ending ("rest"/"restful", "api"/"apis").

    The ending is limited to 3 letters so that "java" does not match "javascript".
    """
    short, long = sorted((a, b), key=len)
    return a == b or (len(short) >= 3 and long.startswith(short) and len(long) - len(short) <= 3)


def grounded_skills(skills: list[str], text: str, *, every_word: bool = False) -> list[str]:
    """Keep only skills sharing a word (or, with every_word, all their words) with the text.

    The 8B model sometimes fills either list with things the job never mentions; this removes those.
    """
    job_words = _words(text)
    kept: dict[str, str] = {}
    for skill in skills:
        found = [any(_same_word(w, j) for j in job_words) for w in _words(skill)]
        if any(found) and (all(found) or not every_word):
            kept.setdefault(skill.casefold(), skill)
    return list(kept.values())


def stated_matches(skills: list[str], text: str) -> list[str]:
    """CV skills the posting names, found by code alone.

    Skipped: names with a dot unless written exactly ("next generation" is not Next.js), and
    "X and Y" entries, which are usually CV headings ("Programming and Data").
    """
    candidates = [s for s in skills if " and " not in s and ("." not in s or s.casefold() in text.casefold())]
    return grounded_skills(candidates, text, every_word=True)


# Every posting asks for these and no CV proves them, so they are noise in a list of gaps.
_SOFT = re.compile(r"analytical|curios|initiative|communicat|team|\blearn|documentation|explain|problem.solving|"
                   r"\bability|motivat|time management|attention to detail|interpersonal", re.I)
_LACK = re.compile(r"\b(lack|lacks|lacking|missing|without|no experience|not have|not show|not mention)\b", re.I)


def drop_false_gaps(reasoning: str, has: list[str]) -> str:
    """Remove sentences saying the candidate lacks a skill that code found in the CV."""
    kept = [s for s in re.split(r"(?<=[.!?])\s+", reasoning)
            if not (_LACK.search(s) and stated_matches(has, s))]
    return " ".join(kept)


def judge(client: OllamaClient, profile: dict, job: dict) -> LLMJudgement:
    snippet_note = "" if job.get("description_is_full") else "\nNOTE: only a short email snippet is available for this job."
    # Without the company name: "Nextwo" is not a mention of Next.js.
    text = f"{job['title']}\n{job.get('description') or ''}"
    # The 8B model sometimes says a skill is missing although the CV lists it, so code checks first.
    verified = stated_matches(profile.get("skills") or [], text)
    known = (f"\n\nALREADY CHECKED, the candidate HAS these skills from the posting (never call them missing): "
             f"{', '.join(verified)}") if verified else ""
    user = (
        f"CANDIDATE PROFILE (JSON):\n{json.dumps(profile, ensure_ascii=False)}\n\n"
        f"JOB POSTING:\n{job_text(job)}{snippet_note}{known}"
    )
    judgement, _ = client.chat_validated(LLMJudgement, JUDGE_PROMPT, user, max_tokens=1000)
    # "Matched" must be in the job AND in the CV; if only the job has it, it is really missing.
    asked = grounded_skills(judgement.matched_skills, text)
    judgement.matched_skills = grounded_skills(
        verified + grounded_skills(asked, json.dumps(profile, ensure_ascii=False), every_word=True), text)
    not_in_cv = [s for s in asked if s not in judgement.matched_skills]
    # A skill already matched, or made only of words from the CV's skills ("React.js"), is not missing.
    matched = {s.casefold() for s in judgement.matched_skills}
    cv_words = _words(" ".join(profile.get("skills") or []))
    languages = _words(" ".join(profile.get("languages") or []))
    judgement.missing_skills = [
        s for s in grounded_skills(not_in_cv + judgement.missing_skills, text)
        if s.casefold() not in matched and not _words(s) <= cv_words
        and not _SOFT.search(s) and not _words(s) & languages
    ]
    judgement.reasoning = drop_false_gaps(
        judgement.reasoning, (profile.get("skills") or []) + (profile.get("languages") or []))
    return judgement


@dataclass
class ScoreOutcome:
    job_id: str
    status: str            # scored | filtered | error
    final_score: float | None = None
    detail: str | None = None


def score_job(
    conn: psycopg.Connection, client: OllamaClient, settings: Settings, profile_row: dict, job: dict
) -> ScoreOutcome:
    job_id = str(job["id"])

    filt = hard_filter(NormalizedJob(source=job["source"], title=job["title"], location=job["location"]))
    if not filt.passed:
        db.mark_filtered(conn, job_id, filt.reason or "filtered")
        return ScoreOutcome(job_id, "filtered", detail=filt.reason)

    # Embedding similarity: mean of the top-3 closest CV chunks.
    job_vec = client.embed([job_text(job)], kind="query")[0]
    sims = db.top_chunk_sims(conn, str(profile_row["id"]), job_vec, k=3)
    sim = sum(sims) / len(sims) if sims else None

    # LLM judgement. A failure is logged and degrades gracefully instead of stopping the batch.
    try:
        j = judge(client, profile_row["structured"], job)
        llm_score, matched, missing = j.score, j.matched_skills, j.missing_skills
        fit, loc_ok, reasoning = j.seniority_fit, j.location_ok, j.reasoning
    except LLMOutputError as e:
        log.error("judgement failed for job %s: %s", job_id, e)
        llm_score, matched, missing, fit, loc_ok = None, [], [], "unknown", None
        reasoning = "The model did not return valid JSON; score is based on embedding similarity only."

    score, confidence = final_score(
        sim, llm_score,
        complete=bool(job["description_is_full"]),
        w_emb=settings.weight_embedding, w_llm=settings.weight_llm,
        snippet_penalty=settings.snippet_penalty,
    )
    db.save_score(conn, job_id, str(profile_row["id"]), {
        "embedding_sim": sim, "llm_score": llm_score,
        "matched_skills": matched, "missing_skills": missing,
        "seniority_fit": fit, "location_ok": loc_ok, "reasoning": reasoning,
        "final_score": score, "confidence": confidence,
        "model": settings.llm_model, "prompt_version": PROMPT_VERSION,
    })
    return ScoreOutcome(job_id, "scored", final_score=score)


def score_pending(
    conn: psycopg.Connection, client: OllamaClient, settings: Settings, limit: int = 20
) -> list[ScoreOutcome]:
    profile = db.get_active_profile(conn)
    if profile is None:
        raise LookupError("no CV profile yet: POST /cv first")
    outcomes: list[ScoreOutcome] = []
    for job in db.jobs_to_score(conn, limit):
        try:
            outcomes.append(score_job(conn, client, settings, profile, job))
            conn.commit()  # keep finished jobs even if a later one fails
        except Exception as e:  # noqa: BLE001 - one bad job must not stop the batch
            conn.rollback()
            log.exception("scoring failed for job %s", job["id"])
            outcomes.append(ScoreOutcome(str(job["id"]), "error", detail=str(e)[:200]))
    return outcomes
