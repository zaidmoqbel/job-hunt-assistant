"""Prepared applications: everything needed to apply, ready to check and send by hand.

Nothing is submitted automatically. The letter comes from letter.py (exact CV text), and form
answers come only from the CV profile or from what the owner saved with /set. Unknown answers are
shown as missing, never guessed.
"""
from __future__ import annotations

import json
import re
from email.message import EmailMessage
from email.policy import SMTP

from . import db

ANSWERS_KEY = "application_answers"
CV_FILE_KEY = "cv_file"

# What application forms often ask that a CV does not say. The owner fills these with /set.
SAVED_ANSWERS = {
    "phone": "Phone number",
    "email": "Contact email",
    "salary": "Expected salary",
    "notice": "Notice period / start date",
    "permit": "Right to work in Jordan",
    "links": "LinkedIn / GitHub",
}

_EMAIL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._%+-]*@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
_NOT_FOR_APPLICATIONS = re.compile(r"no-?reply|do-?not-?reply|unsubscribe|privacy|support|abuse", re.I)
_LIKELY = re.compile(r"hr|career|job|recruit|talent|hiring|cv|resume|apply", re.I)


def find_application_email(description: str) -> str | None:
    """The address a posting gives for applications, preferring ones like careers@ or hr@."""
    found = [e for e in dict.fromkeys(_EMAIL.findall(description or ""))
             if not _NOT_FOR_APPLICATIONS.search(e.split("@")[0])]
    return next((e for e in found if _LIKELY.search(e.split("@")[0])), found[0] if found else None)


def get_answers(conn) -> dict[str, str]:
    return json.loads(db.kv_get(conn, ANSWERS_KEY) or "{}")


def set_answer(conn, key: str, value: str) -> None:
    db.kv_set(conn, ANSWERS_KEY, json.dumps({**get_answers(conn), key: value}, ensure_ascii=False))


def _experience(years: float | None) -> str | None:
    if years is None:
        return None
    months = round(years * 12)
    return f"{months} months" if months < 24 else f"{years:g} years"


def form_answers(profile: dict, saved: dict[str, str], facts: list[str]) -> tuple[str, list[str]]:
    """Returns (text to copy from, keys that still have no answer)."""
    education = (profile.get("education") or [None])[0] or {}
    known = [
        ("Full name", profile.get("full_name")),
        ("Location", profile.get("location")),
        ("Education", ", ".join(x for x in (education.get("degree"), education.get("school"),
                                            education.get("years")) if x)),
        ("Experience", _experience(profile.get("years_experience"))),
        ("Languages", ", ".join(profile.get("languages") or [])),
        *((label, saved.get(key)) for key, label in SAVED_ANSWERS.items()),
    ]
    lines = [f"{label}: {value}" for label, value in known if value]
    if facts:
        lines.append("Why are you a good fit?\n" + "\n".join(f"- {f}" for f in facts[:2]))
    return "\n".join(lines), [k for k in SAVED_ANSWERS if not saved.get(k)]


def with_contact_details(letter: str, saved: dict[str, str]) -> str:
    """Add the owner's phone and email under the signature."""
    return "\n".join([letter, *(saved[k] for k in ("phone", "email") if saved.get(k))])


def build_email(to: str, job: dict, full_name: str | None, letter: str, cv: tuple[str, bytes]) -> tuple[str, bytes]:
    """An unsent email (.eml) with the CV attached. X-Unsent makes mail apps open it as a draft."""
    msg = EmailMessage(policy=SMTP)
    msg["To"] = to
    # Collapse whitespace: a line break in a title must not be able to add headers.
    msg["Subject"] = " ".join(f"Application for {job['title']}{f' - {full_name}' if full_name else ''}".split())
    msg["X-Unsent"] = "1"
    msg.set_content(letter)
    name, data = cv
    msg.add_attachment(data, maintype="application", subtype="pdf", filename=name)
    safe = re.sub(r"[^\w-]+", "_", f"{job.get('company') or ''}_{job['title']}").strip("_")[:60]
    return f"{safe or 'application'}.eml", msg.as_bytes()
