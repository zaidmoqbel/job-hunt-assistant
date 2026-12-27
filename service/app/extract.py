"""Turn an alert email or pasted text into NormalizedJob rows (M1 generic parser).

This is the fallback for sources without a hand-written adapter. The LLM only *reads*
the text and fills a strict schema; then plain code checks its work (e.g. a URL must
literally appear in the source text, otherwise the model made it up and we drop it).
"""
from __future__ import annotations

import re
from html.parser import HTMLParser

from .normalize import canonical_job_url, detect_source
from .ollama import OllamaClient
from .schemas import EmailIn, ExtractionResult, NormalizedJob

PROMPT_VERSION = "extract-v1"
MAX_INPUT_CHARS = 14000   # keeps the prompt inside the model's context window
FULL_DESCRIPTION_CHARS = 500  # shorter than this = an email snippet, not the full posting

EXTRACT_PROMPT = """You read a job alert email or a pasted job posting and extract every distinct job in it.
Rules:
- Return one entry per job. An alert email usually lists several; a pasted posting is usually one.
- Copy values exactly as written. If a value is not in the text, use null. NEVER guess or invent.
- url: copy the link that belongs to that job exactly as it appears in the text, or null.
- description: the job's description text if one is given, otherwise a short snippet or null.
- Ignore unsubscribe links, ads, "similar jobs" footers and anything that is not a job.
Return JSON only."""


class _TextExtractor(HTMLParser):
    """HTML to text that KEEPS link targets, because the job URL is what we dedupe on."""

    BLOCK = {"p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "table", "ul", "ol", "section"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip = 0
        self._href: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("script", "style"):
            self._skip += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")
        elif tag == "a":
            self._href = dict(attrs).get("href")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style"):
            self._skip = max(0, self._skip - 1)
        elif tag == "a" and self._href:
            if self._href.startswith(("http://", "https://")):
                self.parts.append(f" ({self._href}) ")
            self._href = None

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    text = "".join(parser.parts)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n", text).strip()


def email_to_text(email: EmailIn) -> str:
    """Prefer the HTML body (it has the links); fall back to plain text."""
    body = html_to_text(email.body_html) if email.body_html else (email.body_text or "")
    return f"Subject: {email.subject or ''}\nFrom: {email.sender or ''}\n\n{body}".strip()


def extract_jobs(
    client: OllamaClient,
    text: str,
    *,
    sender: str | None = None,
    raw_email_id: str | None = None,
    forced_url: str | None = None,
    received_at=None,
) -> list[NormalizedJob]:
    """Run the LLM extraction and validate every result."""
    source_text = text[:MAX_INPUT_CHARS]
    result, _ = client.chat_validated(ExtractionResult, EXTRACT_PROMPT, source_text)

    jobs: list[NormalizedJob] = []
    for item in result.jobs:
        url = forced_url or item.url
        # Anti-hallucination check: a URL that is not in the source text was invented.
        if url and not forced_url and url not in source_text:
            url = None
        url = canonical_job_url(url) if url else None
        description = (item.description or "").strip()
        try:
            jobs.append(
                NormalizedJob(
                    source=detect_source(url, sender),
                    url=url,
                    title=item.title,
                    company=item.company,
                    location=item.location,
                    employment_type=item.employment_type,
                    description=description,
                    description_is_full=len(description) >= FULL_DESCRIPTION_CHARS,
                    raw_email_id=raw_email_id,
                    posted_at=None,
                )
            )
        except ValueError:
            continue  # title empty after cleaning, skip the entry
    return [j for j in jobs if j.title]
