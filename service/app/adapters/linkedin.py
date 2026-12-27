"""LinkedIn job alert emails. Written against examples/emails/linkedin/sample1.html.

In that layout every job card has: a logo link, a title link (both to /jobs/view/<id>/), then one
line "Company · Location (Hybrid)". Alerts contain no description, so these jobs are snippets.
"""
from __future__ import annotations

import re
from html.parser import HTMLParser

from ..normalize import LINKEDIN_JOB, canonical_job_url
from ..schemas import EmailIn, NormalizedJob

_MODE = re.compile(r"\s*\((on-?site|hybrid|remote)\)\s*$", re.IGNORECASE)


class _CardParser(HTMLParser):
    """Collects (job_id, url, title, detail line) for each job card."""

    def __init__(self) -> None:
        super().__init__()
        self.cards: list[dict] = []
        self._link: tuple[str, str] | None = None  # (job id, url) of the job link we are inside
        self._title: list[str] = []
        self._want_detail = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            href = dict(attrs).get("href") or ""
            m = LINKEDIN_JOB.match(href)
            self._link = (m.group(1), href) if m else None
            self._title = []

    def handle_endtag(self, tag: str) -> None:
        if tag != "a" or self._link is None:
            return
        title = " ".join("".join(self._title).split())
        job_id, url = self._link
        self._link = None
        if title and all(c["id"] != job_id for c in self.cards):
            self.cards.append({"id": job_id, "url": url, "title": title, "detail": ""})
            self._want_detail = True

    def handle_data(self, data: str) -> None:
        if self._link is not None:
            self._title.append(data)
        elif self._want_detail and data.strip():
            self.cards[-1]["detail"] = " ".join(data.split())
            self._want_detail = False


def parse(email: EmailIn) -> list[NormalizedJob]:
    parser = _CardParser()
    parser.feed(email.body_html or "")
    jobs = []
    for card in parser.cards:
        company, sep, location = card["detail"].rpartition(" · ")
        if not sep:  # not the layout we know: keep the job, leave the unknown fields empty
            company = location = ""
        mode = _MODE.search(location)
        jobs.append(NormalizedJob(
            source="linkedin",
            source_job_id=card["id"],
            url=canonical_job_url(card["url"]),
            title=card["title"],
            company=company,
            # "Jordan (Remote)" must reach the location filter as plain "Jordan".
            location=_MODE.sub("", location),
            description=f"Workplace: {mode.group(1)}" if mode else "",
            description_is_full=False,
            raw_email_id=email.id,
        ))
    return jobs
