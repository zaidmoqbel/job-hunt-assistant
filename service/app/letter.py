"""On-demand outputs (M5): the "why you match / what's missing" summary and a cover letter.

Neither can invent facts. The summary formats what scoring already stored. For the letter the
model only CHOOSES which CV bullets and skills fit the job; code then writes the letter with
those bullets word for word. Free-form letters were tried first: the 8B model kept claiming the
posting's requirements as experience, and it approved those claims when asked to check itself.
"""
from __future__ import annotations

import json

from .ollama import OllamaClient
from .schemas import LetterPlan
from .scoring import grounded_skills, job_text

MAX_BULLETS = 4
MAX_SKILLS = 6

PLAN_PROMPT = """You help a candidate choose what to put in a cover letter for ONE job.
You get the job posting, a numbered list of facts from the candidate's CV, and the candidate's skills.
- fact_numbers: the 3 or 4 facts that best show the candidate can do THIS job, best first.
- skills: up to 6 skills from the skills list that the job asks for, copied exactly.
Return JSON only."""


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
        f"Not in your CV: {missing}",
    ]
    if score.get("seniority_fit"):
        lines.append(f"Seniority fit: {score['seniority_fit']}")
    if score.get("reasoning"):
        lines.append(f"Reasoning: {score['reasoning']}")
    if not job.get("description_is_full"):
        lines.append("Note: only an email snippet was available, so this is a cautious estimate.")
    return "\n".join(lines)


def _facts(profile: dict) -> list[tuple[str, str]]:
    """Every CV bullet as (heading, bullet), e.g. ("AI Engineer, Acme (2026)", "Built ...")."""
    facts = []
    for role in profile.get("roles") or []:
        heading = ", ".join(x for x in (role.get("title"), role.get("company")) if x)
        period = f" ({role['period']})" if role.get("period") else ""
        facts += [(heading + period, h) for h in role.get("highlights") or []]
    for project in profile.get("projects") or []:
        details = ", ".join(x for x in (project.get("period"), project.get("status")) if x)
        heading = f"Project: {project['name']}" + (f" ({details})" if details else "")
        facts += [(heading, h) for h in project.get("highlights") or []]
    return facts


def render_letter(profile: dict, job: dict, chosen: list[tuple[str, str]], skills: list[str]) -> str:
    """Write the letter from fixed sentences plus exact CV text."""
    at_company = f" at {job['company']}" if job.get("company") else ""
    parts = ["Dear Hiring Team,", f"I am applying for the {job['title']} position{at_company}".rstrip(".") + "."]
    education = (profile.get("education") or [None])[0]
    if education:
        years = f" ({education['years']})" if education.get("years") else ""
        parts[-1] += " My education: " + ", ".join(
            x for x in (education.get("degree"), education.get("school")) if x) + years + "."
    if chosen:
        grouped: dict[str, list[str]] = {}
        for heading, bullet in chosen:
            grouped.setdefault(heading, []).append(bullet)
        parts.append("The work most relevant to this role:")
        parts += ["\n".join([heading, *(f"- {b}" for b in bullets)]) for heading, bullets in grouped.items()]
    if skills:
        parts.append(f"Relevant skills: {', '.join(skills)}.")
    parts.append("I would welcome the chance to discuss how I can contribute to your team.")
    parts.append("\n".join(x for x in ("Kind regards,", profile.get("full_name")) if x))
    return "\n\n".join(parts)


def draft_cover_letter(client: OllamaClient, profile: dict, job: dict) -> dict:
    """Returns {"letter": str, "warnings": [str], "facts": [the CV bullets used]}."""
    facts = _facts(profile)
    profile_skills = profile.get("skills") or []
    posting = job_text(job, limit=3000)
    numbered = "\n".join(f"{i}. {heading}: {bullet}" for i, (heading, bullet) in enumerate(facts, start=1))
    plan, _ = client.chat_validated(
        LetterPlan, PLAN_PROMPT,
        f"JOB POSTING:\n{posting}\n\nCV FACTS:\n{numbered}\n\nSKILLS:\n{json.dumps(profile_skills, ensure_ascii=False)}",
    )
    # Trust nothing: numbers must exist, skills must be in the CV and relevant to the posting.
    numbers = [n for n in dict.fromkeys(plan.fact_numbers) if 1 <= n <= len(facts)][:MAX_BULLETS]
    # Without the company name: "Nextwo" is not a mention of Next.js.
    asked = f"{job['title']}\n{job.get('description') or ''}"
    # Employers look for real work first, and the model sometimes picks only projects. Role facts
    # come before project facts, so number 1 is the first bullet of the most recent role.
    role_facts = sum(len(r.get("highlights") or []) for r in profile.get("roles") or [])
    if numbers and role_facts and min(numbers) > role_facts:
        numbers = [1, *numbers[:MAX_BULLETS - 1]]
    skills = grounded_skills([s for s in plan.skills if s in profile_skills], asked)[:MAX_SKILLS]
    warnings = [] if numbers else ["no relevant experience was selected from your CV; add some by hand"]
    chosen = [facts[n - 1] for n in numbers]
    return {"letter": render_letter(profile, job, chosen, skills), "warnings": warnings,
            "facts": [bullet for _, bullet in chosen]}
