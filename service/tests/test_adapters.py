"""Email adapters, tested against sanitized real alerts in examples/emails/."""
from pathlib import Path

from app.ingest import parse_email
from app.normalize import canonical_job_url, hard_filter
from app.schemas import EmailIn, ExtractedJob, ExtractionResult

SAMPLES = Path(__file__).resolve().parents[2] / "examples" / "emails"
LINKEDIN = "LinkedIn Job Alerts <jobalerts-noreply@linkedin.com>"


def test_linkedin_sample(fake):
    html = (SAMPLES / "linkedin" / "sample1.html").read_text(encoding="utf-8")
    jobs = parse_email(fake, EmailIn(id="m1", sender=LINKEDIN, body_html=html))
    assert fake.calls == []                                   # no LLM needed
    assert [(j.title, j.company, j.location, j.description) for j in jobs] == [
        ("AI Ops Engineer", "Vodafone", "Ankara", "Workplace: Hybrid"),
        ("Purple Team Engineer", "InfinitumIT", "Istanbul, Türkiye", "Workplace: Hybrid"),
        ("Cloud Operations Expert", "Vodafone", "Greater Istanbul", "Workplace: Hybrid"),
        ("Junior Software Engineer with Accounting Experience", "Sezzle", "Istanbul", "Workplace: Remote"),
    ]
    assert jobs[0].url == "https://www.linkedin.com/jobs/view/4499567508/"
    assert jobs[0].source_job_id == "4499567508" and jobs[0].source == "linkedin" and jobs[0].raw_email_id == "m1"
    assert not any(j.description_is_full for j in jobs)


def _card(detail):
    return f'<a href="https://www.linkedin.com/comm/jobs/view/1/?otpToken=x">Dev</a><p>{detail}</p>'


def test_linkedin_locations_reach_the_filter_cleanly(fake):
    def job(detail):
        return parse_email(fake, EmailIn(sender=LINKEDIN, body_html=_card(detail)))[0]

    assert hard_filter(job("Acme &middot; Amman, Jordan (On-site)")).passed
    assert hard_filter(job("Acme &middot; Jordan (Remote)")).passed       # vague, so the LLM decides
    odd = job("something else")
    assert odd.company is None and odd.location is None                    # unknown is null, never guessed


def test_linkedin_falls_back_to_llm_when_layout_changes(fake):
    url = "https://www.linkedin.com/comm/jobs/view/77/?otpToken=secret"
    fake.extraction = ExtractionResult(jobs=[ExtractedJob(title="Dev", url=url)])
    jobs = parse_email(fake, EmailIn(sender=LINKEDIN, body_text=f"Dev {url}"))
    assert len(fake.calls) == 1 and jobs[0].url == "https://www.linkedin.com/jobs/view/77/"   # token removed


def test_canonical_job_url():
    assert canonical_job_url("https://jo.linkedin.com/jobs/view/dev-at-acme-99?trk=x") == "https://www.linkedin.com/jobs/view/99/"
    assert canonical_job_url("https://bayt.com/job/5?x=1") == "https://bayt.com/job/5?x=1"
