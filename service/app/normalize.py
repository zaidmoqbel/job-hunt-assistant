"""Pure helper functions: URL normalization, hashing, dedupe keys, and the hard filters.

Nothing here touches the network or the database, so it is easy to unit-test.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from .schemas import NormalizedJob

# Query parameters that only track the click, never identify the job. Kept deliberately
# conservative: when a new source is added and its sample email is inspected, extend this
# list for that source rather than guessing (a wrongly stripped param can merge two jobs).
TRACKING_PARAMS = {
    "gclid", "fbclid", "mc_cid", "mc_eid", "trk", "trkemail", "trackingid", "refid",
    "lipi", "midtoken", "midsig", "otptoken", "ebp",
}


def normalize_url(url: str) -> str:
    """Lowercase scheme/host, drop fragment + tracking params, sort the rest, trim trailing slash."""
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower() or "https"
    host = parts.netloc.lower()
    if host.endswith(":443") and scheme == "https":
        host = host[:-4]
    if host.endswith(":80") and scheme == "http":
        host = host[:-3]
    query = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not k.lower().startswith("utm_") and k.lower() not in TRACKING_PARAMS
    ]
    query.sort()
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((scheme, host, path, urlencode(query), ""))


LINKEDIN_JOB = re.compile(r"https?://(?:[a-z]+\.)?linkedin\.com/(?:comm/)?jobs/view/(?:[^/?#]*-)?(\d+)", re.IGNORECASE)


def canonical_job_url(url: str) -> str:
    """Short public link for a LinkedIn job; other URLs are returned unchanged.

    Links in LinkedIn emails carry per-recipient tokens (otpToken, midToken...). They must not be
    stored or forwarded, and they differ in every email, which would also defeat dedupe.
    """
    m = LINKEDIN_JOB.match(url.strip())
    return f"https://www.linkedin.com/jobs/view/{m.group(1)}/" if m else url


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _norm_text(text: str | None) -> str:
    """Casefold, strip punctuation, collapse spaces. Arabic letters survive (\\w is Unicode-aware)."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"[\W_]+", " ", text).strip()


def dedupe_key(job: NormalizedJob) -> str:
    """Secondary duplicate check: the same posting arriving from two sources."""
    return "|".join(_norm_text(x) for x in (job.company, job.title, job.location))


def url_hash(job: NormalizedJob) -> str:
    """Primary key for dedupe. Postings without a URL hash their dedupe key instead."""
    if job.url:
        return _sha(normalize_url(job.url))
    return _sha("nourl:" + dedupe_key(job))


# ---- source detection ---------------------------------------------------------------

_DOMAINS = {
    "linkedin.com": "linkedin",
    "indeed.com": "indeed",
    "bayt.com": "bayt",
    "akhtaboot.com": "akhtaboot",
    "opensooq.com": "opensooq",
}


def detect_source(url: str | None = None, sender: str | None = None) -> str:
    """Decide the source from the job URL first, then the email sender. Falls back to 'manual'."""
    for candidate in (url, sender):
        if not candidate:
            continue
        text = candidate.lower()
        for domain, source in _DOMAINS.items():
            if domain in text:
                return source
    return "manual"


# ---- hard filters (SKILLS.md section 9, step 1) -------------------------------------

def location_status(location: str | None) -> str:
    """'yes' = Amman, 'no' = clearly elsewhere, 'unknown' = missing or too vague to decide.

    A bare "Jordan" is 'unknown' (could be Irbid, Aqaba...), so the LLM judges it later.
    Arabic "عمان" also spells Oman, so it only counts when "Oman"/"سلطنة" is absent.
    """
    if not location or not location.strip():
        return "unknown"
    text = unicodedata.normalize("NFKC", location).casefold()
    if "amman" in text or "عمّان" in text:
        return "yes"
    if "عمان" in text:
        return "no" if ("سلطنة" in text or "oman" in text) else "yes"
    if re.fullmatch(r"\W*(jordan|الأردن|الاردن|jo)\W*", text):
        return "unknown"
    return "no"


SENIOR_TITLE = re.compile(
    r"\b(senior|sr|lead|principal|staff|head of|manager|director|vp|chief|architect)\b"
    r"|مدير|رئيس|كبير",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class FilterResult:
    passed: bool
    reason: str | None = None


def hard_filter(job: NormalizedJob) -> FilterResult:
    """Cheap checks that run before any model is called."""
    if location_status(job.location) == "no":
        return FilterResult(False, f"location not Amman: {job.location}")
    if SENIOR_TITLE.search(job.title):
        return FilterResult(False, f"title looks too senior: {job.title}")
    return FilterResult(True)
