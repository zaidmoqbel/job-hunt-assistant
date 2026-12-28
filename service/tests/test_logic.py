"""Pure-logic tests: scoring maths, CV chunking, extraction checks, letter guard, Telegram parsing, digest."""
import json
import uuid
from datetime import date

import pytest

from app.cv import MAX_CHUNK_CHARS, extract_profile, split_cv, years_from_roles
from app.digest import build_keyboard, format_job_message
from app.extract import extract_jobs, html_to_text
from app.letter import draft_cover_letter, format_summary
from app.scoring import SIM_HIGH, SIM_LOW, embedding_to_score, final_score, grounded_skills, judge
from app.schemas import ExtractedJob, ExtractionResult
from app.telegram import parse_callback_data
from app.ollama import OllamaClient, LLMOutputError, strip_think
from app.schemas import CVStructured, LetterPlan, LLMJudgement, Role
from app.ollama import strict_schema

# ---- scoring maths -------------------------------------------------------------------

def test_embedding_to_score_clamps_and_scales():
    assert embedding_to_score(None) == 0
    assert embedding_to_score(0.0) == 0
    assert embedding_to_score(1.0) == 100
    assert embedding_to_score((SIM_LOW + SIM_HIGH) / 2) == pytest.approx(50)


def kw(**o):
    base = dict(complete=True, w_emb=0.3, w_llm=0.7, snippet_penalty=0.85)
    base.update(o)
    return base


def test_final_score_weighted():
    score, conf = final_score((SIM_LOW + SIM_HIGH) / 2, 80, **kw())   # emb 50, llm 80 -> 0.3*50 + 0.7*80 = 71
    assert score == 71.0 and conf == "normal"


def test_final_score_snippet_penalty_and_low_confidence():
    score, conf = final_score((SIM_LOW + SIM_HIGH) / 2, 80, **kw(complete=False))
    assert score == pytest.approx(71 * 0.85, abs=0.06) and conf == "low"


def test_final_score_without_llm_is_discounted():
    score, conf = final_score(SIM_HIGH, None, **kw())
    assert score == 60.0 and conf == "low"


def test_grounded_skills_drops_cv_dump():
    job = "Data Analyst. Write SQL, build REST APIs in C++. Some Python is a plus."
    assert grounded_skills(["SQL", "Next.js", "RESTful APIs", "python", "Python", "C#", "C++", "Jira"], job) == [
        "SQL", "RESTful APIs", "python", "C++"]


def test_judge_never_claims_skills_the_cv_lacks(fake):
    """Real case: 'Java' was reported as matched because the CV says JavaScript."""
    fake.judgement = LLMJudgement(matched_skills=["Java", "React", "JavaScript", "hybrid retrieval"],
                                  missing_skills=["React.js", "Node.js"], location_ok=True, reasoning="r", score=70)
    profile = {"skills": ["JavaScript", "React", "hybrid retrieval"]}
    job = {"title": "Engineer (Java, Node.js & React.js)", "company": "Acme", "location": "Amman", "description": "Workplace: Hybrid"}
    j = judge(fake, profile, job)
    assert j.matched_skills == ["React"] and j.missing_skills == ["Java", "Node.js"]


def test_judge_ignores_accidental_word_matches(fake):
    """Real cases from LinkedIn alerts, where only the title is known."""
    fake.judgement = LLMJudgement(matched_skills=["on-page SEO", "Next.js", "Penetration Testing", "prompt engineering"],
                                  missing_skills=["Software Engineering"], location_ok=True, reasoning="r", score=40)
    profile = {"skills": ["on-page SEO", "Next.js", "prompt engineering"], "roles": [{"highlights": ["testing and code review"]}]}
    job = {"title": "Penetration Testing Engineer", "company": "Nextwo Co.", "location": "Amman", "description": "Workplace: On-site"}
    j = judge(fake, profile, job)
    assert j.matched_skills == [] and j.missing_skills == ["Penetration Testing"]


def test_judge_never_calls_a_cv_skill_missing(fake):
    """Real case: the model said the candidate lacks Git, SQL and Linux, all listed in the CV."""
    fake.judgement = LLMJudgement(
        matched_skills=["Python"], missing_skills=["Git", "Linux", "Docker", "curiosity", "ability to learn new tools",
                                                   "good command of English"], location_ok=True, score=74,
        reasoning="Python fits well. However, the candidate lacks Git, SQL and Linux. They lack Docker.")
    profile = {"skills": ["Python", "SQL", "Git", "Linux", "Next.js", "RESTful APIs", "Programming and Data", "Jira"],
               "languages": ["Arabic", "English"]}
    job = {"title": "AI Engineer", "description": "The next generation of AI. Python programming, Git, SQL, data, "
                                                  "REST APIs, Linux tools. Docker is a plus. Curiosity, "
                                                  "ability to learn new tools, good command of English."}
    j = judge(fake, profile, job)
    assert j.matched_skills == ["Python", "SQL", "Git", "Linux", "RESTful APIs"]
    assert j.missing_skills == ["Docker"]
    assert j.reasoning == "Python fits well. They lack Docker."
    assert "Python, SQL, Git, Linux, RESTful APIs" in fake.calls[-1][1]


# ---- CV chunking ---------------------------------------------------------------------

CV = """Jane Doe
jane@example.com

# Skills
Python, SQL, Docker

# Experience
## Intern at Acme
- Built a REST API
- Wrote tests

# Education
BSc Computer Engineering
"""


def test_split_cv_sections():
    chunks = split_cv(CV)
    names = [n for n, _ in chunks]
    assert names[0] == "header" and "Skills" in names and "Education" in names
    assert any("REST API" in t for _, t in chunks)


def test_split_cv_long_section_is_split():
    long_cv = "# Projects\n" + "\n\n".join(f"- project number {i} " + "x" * 200 for i in range(10))
    chunks = split_cv(long_cv)
    assert len(chunks) > 1
    assert all(len(t) <= MAX_CHUNK_CHARS + 260 for _, t in chunks)


def test_split_cv_empty():
    assert split_cv("   \n\n") == []


def test_strict_schema_requires_every_field():
    schema = strict_schema(CVStructured)
    assert set(schema["required"]) == set(CVStructured.model_fields)
    assert set(schema["$defs"]["Role"]["required"]) == set(Role.model_fields)   # nested models too


def _years(*periods, today=date(2026, 12, 27)):
    return years_from_roles(CVStructured(roles=[Role(title="x", period=p) for p in periods]), today)


def test_years_from_roles():
    assert _years("September 2026 - December 2026", "July 2025 - September 2025") == 0.6   # 4 + 3 months
    assert _years("Jan 2026 - Jun 2026", "Apr 2026 - Jun 2026") == 0.5                     # overlap counted once
    assert _years("Jan 2026 - Present") == 1.0
    assert _years("Jan 2026 - Dec 2030") == 1.0                                            # future is not experience
    assert _years("2021 - 2026", None) is None                                             # too vague to count


def test_extract_profile_dedupes_skills_and_ignores_model_years(fake):
    fake.profile = CVStructured(skills=["Python", "SQL", "python"], years_experience=9)
    profile = extract_profile(fake, "cv")
    assert profile.skills == ["Python", "SQL"] and profile.years_experience is None


# ---- HTML / extraction ---------------------------------------------------------------

def test_html_to_text_keeps_links_and_drops_scripts():
    html = '<style>x{}</style><p>Hi</p><a href="https://j.com/1?x=1">Dev job</a><script>evil()</script>'
    text = html_to_text(html)
    assert "https://j.com/1?x=1" in text and "Dev job" in text
    assert "evil" not in text and "x{}" not in text


def test_extract_drops_invented_urls(fake):
    email_text = "Dev job at Acme in Amman https://real.example/job/1"
    fake.extraction = ExtractionResult(jobs=[
        ExtractedJob(title="Dev", company="Acme", location="Amman", url="https://real.example/job/1"),
        ExtractedJob(title="Ghost", company="Nobody", url="https://invented.example/zzz"),
    ])
    jobs = extract_jobs(fake, email_text, sender="x@linkedin.com")
    assert jobs[0].url == "https://real.example/job/1"
    assert jobs[1].url is None                      # invented -> dropped, not trusted
    assert jobs[0].description_is_full is False     # no long description, so a snippet
    assert jobs[0].source == "linkedin"             # URL domain is unknown, so the sender decides


def test_extract_uses_sender_for_source(fake):
    fake.extraction = ExtractionResult(jobs=[ExtractedJob(title="Dev")])
    jobs = extract_jobs(fake, "text", sender="Bayt <alerts@bayt.com>")
    assert jobs[0].source == "bayt"


def test_extract_forced_url_kept(fake):
    fake.extraction = ExtractionResult(jobs=[ExtractedJob(title="Dev", description="d" * 600)])
    jobs = extract_jobs(fake, "text", forced_url="https://pasted.example/1")
    assert jobs[0].url == "https://pasted.example/1" and jobs[0].description_is_full


# ---- LLM JSON validation loop (real OllamaClient, fake transport) ----------------------

class _Resp:
    def __init__(self, content):
        self._c = content

    def raise_for_status(self):
        pass

    def json(self):
        return {"message": {"content": self._c}}


class _Http:
    def __init__(self, replies):
        self.replies = list(replies)
        self.posts = []

    def post(self, path, json):
        self.posts.append(json)
        return _Resp(self.replies.pop(0))


def _client(replies, settings):
    return OllamaClient(settings, http=_Http(replies))


GOOD = json.dumps({"score": 70, "matched_skills": [], "missing_skills": [], "seniority_fit": "good",
                   "location_ok": True, "reasoning": "ok"})


def test_chat_validated_retries_once(settings):
    c = _client(["not json at all", GOOD], settings)
    obj, attempts = c.chat_validated(LLMJudgement, "s", "u")
    assert obj.score == 70 and attempts == 2
    assert c.http.posts[0]["think"] is False and "properties" in c.http.posts[0]["format"]


def test_chat_validated_gives_up(settings):
    c = _client(["{}", '{"score": 500}'], settings)
    with pytest.raises(LLMOutputError):
        c.chat_validated(LLMJudgement, "s", "u")


def test_strip_think():
    assert strip_think("<think>hmm</think>\nHello") == "Hello"


# ---- cover letter guard + summary ------------------------------------------------------

def test_letter_uses_only_cv_text_and_verified_choices(fake):
    profile = {"full_name": "Test Person", "skills": ["Python", "Jira"],
               "education": [{"degree": "BSc", "school": "Example University", "years": None}],
               "roles": [{"title": "Intern", "company": "Bank", "period": "2025", "highlights": ["Built a REST API", "Wrote SQL"]}],
               "projects": [{"name": "MyApp", "period": None, "status": "in development", "highlights": ["Building an n8n flow"]}]}
    job = {"title": "Dev", "company": "Acme", "description": "Python and Docker"}
    # 99 does not exist, Docker is not in the CV, Jira is not in the posting: all must be dropped
    fake.plan = LetterPlan(fact_numbers=[3, 99, 1, 3], skills=["Python", "Docker", "Jira"])
    result = draft_cover_letter(fake, profile, job)
    letter = result["letter"]
    assert "Project: MyApp (in development)\n- Building an n8n flow" in letter
    assert "Intern, Bank (2025)\n- Built a REST API" in letter and "Wrote SQL" not in letter
    assert "Relevant skills: Python." in letter and "Docker" not in letter
    assert letter.endswith("Kind regards,\nTest Person") and result["warnings"] == []


def test_letter_always_includes_work_experience(fake):
    """Real case: the model chose only projects and left out the paid job."""
    profile = {"skills": [], "roles": [{"title": "AI Engineer", "highlights": ["Tested code", "Wrote docs"]}],
               "projects": [{"name": "P", "highlights": ["a1", "b2", "c3", "d4"]}]}
    fake.plan = LetterPlan(fact_numbers=[3, 4, 5, 6])
    assert draft_cover_letter(fake, profile, {"title": "Dev"})["facts"] == ["Tested code", "a1", "b2", "c3"]
    fake.plan = LetterPlan(fact_numbers=[3, 2])
    assert draft_cover_letter(fake, profile, {"title": "Dev"})["facts"] == ["a1", "Wrote docs"]


def test_letter_company_name_is_not_a_skill_and_dots_are_not_doubled(fake):
    """Real case: "at Nextwo Co.. " and Next.js listed because of the company name."""
    fake.plan = LetterPlan(fact_numbers=[1], skills=["Next.js", "AI agents"])
    profile = {"skills": ["Next.js", "AI agents"], "roles": [{"title": "Dev", "highlights": ["Built it"]}]}
    letter = draft_cover_letter(fake, profile, {"title": "AI Engineer", "company": "Nextwo Co."})["letter"]
    assert "at Nextwo Co.\n" in letter and "Co.." not in letter
    assert "Relevant skills: AI agents." in letter


def test_letter_warns_when_nothing_was_selected(fake):
    fake.plan = LetterPlan(fact_numbers=[7])
    assert draft_cover_letter(fake, {"skills": []}, {"title": "Dev"})["warnings"]


def test_format_summary():
    job = {"title": "Dev", "company": "Acme", "description_is_full": False}
    score = {"final_score": 71.2, "confidence": "low", "matched_skills": ["python"],
             "missing_skills": ["aws"], "seniority_fit": "good", "reasoning": "Fine."}
    s = format_summary(job, score)
    assert "python" in s and "aws" in s and "snippet" in s
    assert "not been scored" in format_summary(job, None)


# ---- Telegram + digest -----------------------------------------------------------------

def test_parse_callback_data():
    jid = str(uuid.uuid4())
    assert parse_callback_data(f"draft:{jid}") == ("draft", jid)
    assert parse_callback_data(f"apply:{jid}") == ("apply", jid)
    assert parse_callback_data(f"applied:{jid}") == ("applied", jid)
    assert parse_callback_data(f"delete:{jid}") is None
    assert parse_callback_data("apply:not-a-uuid") is None
    assert parse_callback_data("apply") is None
    assert parse_callback_data(None) is None


def test_keyboard_fits_telegram_limits():
    jid = str(uuid.uuid4())
    kb = build_keyboard(jid, "https://x.com/j/1")
    buttons = kb["inline_keyboard"][0]
    assert [b["text"] for b in buttons] == ["Apply", "Skip"]
    assert all(len(b["callback_data"].encode()) <= 64 for b in buttons)
    assert kb["inline_keyboard"][1][0]["url"] == "https://x.com/j/1"
    assert len(build_keyboard(jid, "javascript:alert(1)")["inline_keyboard"]) == 1   # no unsafe link button


def test_format_job_message():
    job = {"title": "Dev_*", "company": "Acme", "location": "Amman", "description_is_full": False}
    score = {"final_score": 82.4, "llm_score": 85, "embedding_sim": 0.61, "matched_skills": ["python"],
             "missing_skills": [], "reasoning": "Good."}
    text = format_job_message(job, score)
    assert "Dev_*" in text and "82/100" in text and "python" in text and "snippet" in text
    assert len(text) <= 3800


def test_httpx_request_logging_is_off():
    """Its INFO lines contain the full Telegram URL, which includes the bot token."""
    import logging

    import app.main  # noqa: F401 - importing it configures logging

    assert not logging.getLogger("httpx").isEnabledFor(logging.INFO)


def test_runaway_answer_is_capped_and_retried(settings):
    """A cut-off answer is invalid JSON; the retry must be limited too and not fully deterministic."""
    import httpx

    good = json.dumps({"matched_skills": [], "missing_skills": [], "seniority_fit": "good",
                       "location_ok": True, "reasoning": "ok", "score": 50})
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": good if len(sent) == 2 else '{"matched_skills": ["' + "a" * 9000}})

    client = OllamaClient(settings, httpx.Client(transport=httpx.MockTransport(handler), base_url="http://x"))
    result, attempts = client.chat_validated(LLMJudgement, "s", "u", max_tokens=1000)
    assert result.score == 50 and attempts == 2
    assert [p["options"]["num_predict"] for p in sent] == [1000, 1000]
    assert sent[0]["options"]["temperature"] == 0 and sent[1]["options"]["temperature"] > 0
    assert len(sent[1]["messages"][2]["content"]) <= 2000
