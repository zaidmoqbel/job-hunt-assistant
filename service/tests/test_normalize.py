from app.normalize import (dedupe_key, detect_source, hard_filter, location_status, normalize_url, url_hash)
from app.schemas import NormalizedJob


def job(**kw):
    base = dict(source="manual", title="Junior Backend Developer", company="Example Co", location="Amman, Jordan")
    base.update(kw)
    return NormalizedJob(**base)


def test_url_strips_tracking_and_fragment_and_sorts():
    a = normalize_url("HTTPS://Example.com/jobs/123/?utm_source=x&b=2&a=1&trackingId=zzz#top")
    assert a == "https://example.com/jobs/123?a=1&b=2"


def test_same_job_different_tracking_gives_same_hash():
    a = job(url="https://x.com/j/1?utm_campaign=a&refId=111")
    b = job(url="https://x.com/j/1?utm_campaign=b&refId=222")
    assert url_hash(a) == url_hash(b)


def test_different_job_ids_stay_different():
    assert url_hash(job(url="https://x.com/j?id=1")) != url_hash(job(url="https://x.com/j?id=2"))


def test_no_url_hashes_dedupe_key():
    a, b = job(), job(title="  junior backend DEVELOPER ")
    assert url_hash(a) == url_hash(b)
    assert dedupe_key(a) == dedupe_key(b)


def test_dedupe_key_keeps_arabic():
    k = dedupe_key(job(title="مطور برمجيات", company="شركة", location="عمان"))
    assert "مطور" in k


def test_detect_source():
    assert detect_source(url="https://www.linkedin.com/jobs/view/1") == "linkedin"
    assert detect_source(sender="Bayt <alerts@bayt.com>") == "bayt"
    assert detect_source(url="https://akhtaboot.com/x") == "akhtaboot"
    assert detect_source(url="https://example.com") == "manual"
    assert detect_source() == "manual"


def test_location_status():
    assert location_status("Amman, Jordan") == "yes"
    assert location_status("عمّان، الأردن") == "yes"
    assert location_status("عمان") == "yes"
    assert location_status("سلطنة عمان") == "no"       # Oman, not Amman
    assert location_status("Muscat, Oman") == "no"
    assert location_status("Dubai") == "no"
    assert location_status("Jordan") == "unknown"
    assert location_status(None) == "unknown"
    assert location_status("  ") == "unknown"


def test_hard_filter():
    assert hard_filter(job()).passed
    assert hard_filter(job(location=None)).passed                       # unknown location: LLM decides
    assert not hard_filter(job(location="Dubai")).passed
    assert not hard_filter(job(title="Senior Backend Engineer")).passed
    assert not hard_filter(job(title="Engineering Manager")).passed
    assert not hard_filter(job(title="مدير تقنية المعلومات")).passed
    assert hard_filter(job(title="Seniority Analyst Trainee")).passed   # 'seniority' is not 'senior'
