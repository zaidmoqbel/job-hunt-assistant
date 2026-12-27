"""End-to-end test against a real Postgres + pgvector, with a fake Ollama.

Run:  TEST_DATABASE_URL=postgresql://user@host/db pytest   (the public schema is wiped!)
"""
import uuid

import pytest
from fastapi.testclient import TestClient

from app import db
from app.main import app, get_client, get_settings
from app.schemas import ExtractedJob, ExtractionResult
from app.telegram import handle_callback

CV_TEXT = "# Skills\nPython, SQL, FastAPI, Docker\n\n# Experience\n- Built a REST API in Python at a bank internship\n\n# Education\nBSc Computer Engineering, Example University\n"

EMAIL = {
    "id": "gmail-1",
    "sender": "Job Alerts <alerts@example.com>",
    "subject": "3 new jobs",
    "body_html": '<a href="https://jobs.example/1?utm_source=email">Junior Python Developer</a> Acme Amman '
                 '<a href="https://jobs.example/2">Backend Engineer</a> Beta Dubai '
                 '<a href="https://jobs.example/3">Senior Data Lead</a> Gamma Amman',
}


@pytest.fixture
def client(pg_url, fake, settings):
    from dataclasses import replace

    # digest_min_score=0: the fake bag-of-words embeddings give low similarities, so the real
    # cutoff of 50 would hide the job. The cutoff itself is covered by test_min_score_cutoff.
    s = replace(settings, database_url=pg_url, digest_min_score=0)
    app.dependency_overrides[get_settings] = lambda: s
    app.dependency_overrides[get_client] = lambda: fake
    yield TestClient(app), s
    app.dependency_overrides.clear()


def _set_extraction(fake):
    fake.extraction = ExtractionResult(jobs=[
        ExtractedJob(title="Junior Python Developer", company="Acme", location="Amman, Jordan",
                     url="https://jobs.example/1?utm_source=email", description="Python REST API work"),
        ExtractedJob(title="Backend Engineer", company="Beta", location="Dubai", url="https://jobs.example/2"),
        ExtractedJob(title="Senior Data Lead", company="Gamma", location="Amman", url="https://jobs.example/3"),
    ])


def test_full_pipeline(client, fake):
    c, s = client
    assert c.get("/health").json()["database"] is True

    # CV (M2)
    r = c.post("/cv", json={"text": CV_TEXT})
    assert r.status_code == 200 and r.json()["chunks"] >= 3 and r.json()["version"] == 1
    assert c.post("/cv", json={"text": CV_TEXT}).json()["version"] == 2     # new version replaces the old
    assert c.get("/cv").json()["version"] == 2

    # scoring before any job exists is fine; scoring with no CV is a clear 409 (checked later)

    # Ingestion (M1) + dedupe
    _set_extraction(fake)
    r = c.post("/ingest/email", json=EMAIL)
    assert r.status_code == 200 and r.json()["created"] == 3
    again = c.post("/ingest/email", json=EMAIL).json()
    assert again["created"] == 0 and again["duplicates"] == 3

    # same company/title/location from a different URL is still a duplicate
    fake.extraction = ExtractionResult(jobs=[
        ExtractedJob(title="junior python developer", company="ACME", location="Amman, Jordan", url=None)])
    assert c.post("/ingest/email", json=EMAIL).json()["duplicates"] == 1

    # Scoring (M3): Dubai + senior are filtered, one is scored
    r = c.post("/score/run")
    assert r.status_code == 200
    assert r.json()["counts"] == {"scored": 1, "filtered": 2}
    assert len(c.get("/jobs", params={"status": "filtered"}).json()) == 2
    assert c.post("/score/run").json()["counts"] == {}                       # nothing left to score

    # Digest (M4)
    items = c.get("/digest").json()
    assert len(items) == 1 and "Junior Python Developer" in items[0]["text"]
    assert items[0]["keyboard"]["inline_keyboard"][0][0]["callback_data"].startswith("apply:")
    assert c.post("/digest/send").status_code == 503                         # Telegram not configured

    job_id = items[0]["job_id"]
    assert c.post("/feedback", json={"job_id": job_id, "action": "skip"}).json() == {"ok": True}
    assert len(c.get("/jobs", params={"status": "skipped"}).json()) == 1
    assert c.post("/feedback", json={"job_id": str(uuid.uuid4()), "action": "skip"}).status_code == 404
    assert c.post("/feedback", json={"job_id": "nope", "action": "skip"}).status_code == 422

    # On-demand outputs (M5)
    assert "Why you match: python" in c.get(f"/jobs/{job_id}/summary").json()["summary"]
    letter = c.post(f"/jobs/{job_id}/letter").json()
    assert letter["letter"].startswith("Dear Hiring Team") and letter["warnings"] == []


def test_min_score_cutoff(client, fake, pg_url):
    c, _ = client
    c.post("/cv", json={"text": CV_TEXT})
    _set_extraction(fake)
    c.post("/ingest/email", json=EMAIL)
    c.post("/score/run")
    with db.connect(pg_url) as conn:
        assert len(db.top_unsent(conn, 5, 0)) == 1
        assert db.top_unsent(conn, 5, 101) == []


def test_scoring_without_cv_is_409(client, fake):
    c, _ = client
    _set_extraction(fake)
    c.post("/ingest/email", json=EMAIL)
    assert c.post("/score/run").status_code == 409


def test_paste_and_batch(client, fake):
    c, _ = client
    fake.extraction = ExtractionResult(jobs=[ExtractedJob(title="Data Analyst", company="Delta", location="Amman")])
    text = "Data Analyst at Delta in Amman. " * 10
    r = c.post("/ingest/paste", json={"text": text, "url": "https://pasted.example/9"})
    assert r.json()["created"] == 1
    job = c.get("/jobs").json()[0]
    assert job["description_is_full"] is True and job["url"] == "https://pasted.example/9"

    batch = [{"source": "bayt", "title": "QA Intern", "company": "Eps", "location": "Amman, Jordan",
              "url": "https://bayt.example/q"}]
    assert c.post("/ingest/batch", json=batch).json()["created"] == 1
    assert c.post("/ingest/batch", json=batch).json()["duplicates"] == 1


def test_pasting_full_text_upgrades_a_snippet_and_rescores(client, fake):
    c, _ = client
    c.post("/cv", json={"text": CV_TEXT})
    snippet = {"source": "linkedin", "title": "Junior Dev", "company": "Acme", "location": "Amman",
               "url": "https://www.linkedin.com/jobs/view/123/"}
    c.post("/ingest/batch", json=[snippet])
    c.post("/score/run")
    fake.extraction = ExtractionResult(jobs=[ExtractedJob(title="Junior Dev", company="Acme", location="Amman")])
    text = "Junior Dev at Acme in Amman. Python and SQL. " * 5
    paste = {"text": text, "url": "https://www.linkedin.com/comm/jobs/view/123/?otpToken=secret"}
    assert c.post("/ingest/paste", json=paste).json()["duplicates"] == 1
    job, = c.get("/jobs").json()
    assert job["description_is_full"] is True and job["description"] == text
    assert job["status"] == "new" and c.post("/score/run").json()["counts"] == {"scored": 1}
    c.post("/ingest/paste", json=paste)                       # pasting again changes nothing
    assert c.get("/jobs").json()[0]["status"] == "scored"


def test_digest_once_per_day(client, fake, monkeypatch):
    from dataclasses import replace

    c, s = client
    bot = FakeBot()
    monkeypatch.setattr("app.main.TelegramBot", lambda settings: bot)
    app.dependency_overrides[get_settings] = lambda: replace(s, telegram_token="t", telegram_chat_id="42")
    send = lambda: c.post("/digest/send", params={"once_per_day": True}).json()   # noqa: E731

    def add(n):
        c.post("/ingest/batch", json=[{"source": "manual", "title": f"Dev {n}", "company": "Acme", "location": "Amman"}])
        c.post("/score/run")

    c.post("/cv", json={"text": CV_TEXT})
    assert send()["skipped"] == "no new matches" and bot.sent == []   # quiet, and today is not used up
    add(1)
    assert send() == {"sent": 1}
    add(2)
    assert send()["skipped"] == "already sent today"
    assert c.post("/digest/send").json() == {"sent": 1}                # sending by hand always works


def test_overlapping_batches_at_the_same_time(client):
    """Real case: 60 alerts posted together, listing the same jobs in different orders."""
    from concurrent.futures import ThreadPoolExecutor

    c, _ = client
    jobs = [{"source": "linkedin", "title": f"Dev {i}", "company": f"C{i}", "location": "Amman",
             "url": f"https://www.linkedin.com/jobs/view/{i}/"} for i in range(40)]
    batches = [jobs if n % 2 else jobs[::-1] for n in range(12)]
    with ThreadPoolExecutor(12) as pool:
        codes = list(pool.map(lambda b: c.post("/ingest/batch", json=b).status_code, batches))
    assert codes == [200] * 12 and len(c.get("/jobs").json()) == 40


def test_embedding_similarity_orders_by_relevance(client, fake, pg_url):
    c, s = client
    c.post("/cv", json={"text": CV_TEXT})
    with db.connect(pg_url) as conn:
        profile = db.get_active_profile(conn)
        close = fake.embed(["Python SQL FastAPI Docker REST API"], "query")[0]
        far = fake.embed(["plumbing welding carpentry"], "query")[0]
        assert db.top_chunk_sims(conn, str(profile["id"]), close)[0] > db.top_chunk_sims(conn, str(profile["id"]), far)[0]


class FakeBot:
    def __init__(self):
        self.sent, self.answers = [], []

    def send(self, text, keyboard=None):
        self.sent.append(text)

    def answer_callback(self, cid, text):
        self.answers.append(text)


def test_telegram_callbacks(client, fake, pg_url, settings):
    from dataclasses import replace

    c, _ = client
    s = replace(settings, database_url=pg_url, telegram_token="t", telegram_chat_id="42")
    c.post("/cv", json={"text": CV_TEXT})
    _set_extraction(fake)
    c.post("/ingest/email", json=EMAIL)
    c.post("/score/run")
    job_id = c.get("/digest").json()[0]["job_id"]

    def update(data, chat=42):
        return {"update_id": 1, "callback_query": {"id": "cb", "data": data, "message": {"chat": {"id": chat}}}}

    bot = FakeBot()
    with db.connect(pg_url) as conn:
        handle_callback(update(f"apply:{job_id}", chat=999), s, bot, fake, conn)      # stranger: ignored
        assert bot.answers == [] and bot.sent == []

        handle_callback(update(f"apply:{job_id}"), s, bot, fake, conn)
        assert bot.answers[-1] == "Marked as applied"
        assert db.get_job(conn, job_id)["status"] == "applied"

        handle_callback(update(f"draft:{job_id}"), s, bot, fake, conn)
        assert "Dear Hiring Team" in bot.sent[-1]

        handle_callback(update("hack:../../x"), s, bot, fake, conn)
        assert bot.answers[-1] == "Unknown action"
