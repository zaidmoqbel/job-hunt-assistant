# SKILLS.md: Job-Hunt Assistant

Reference file for Claude. Read this at the start of every session on this project (the owner pastes or uploads it). It holds the goal, working agreement, architecture, schema, source notes, and milestone status. If anything here conflicts with what the owner says in chat, the chat wins; then update this file.

## 1. Goal

Rank job postings in Amman, Jordan against the owner's CV and deliver the best matches to Telegram, with an on-demand "why you match / what's missing" summary and a tailored cover letter draft. Everything runs locally (n8n, Ollama, Postgres). The project is also a portfolio piece, so measurable evaluation matters as much as the automation.

## 2. Working agreement

- **Claude writes the code; the owner copies, runs, and commits it.** Claude gives complete, working files for the current milestone, with the exact path for each and the commands to run.
- **The owner is also learning.** Every file comes with a short explanation of what it does and why it is built that way. After each milestone Claude adds a "check yourself" note: one or two things to predict or try, so the owner understands the code and can explain it in an interview.
- **One milestone at a time** for verification. Each milestone has a goal, tasks, a "done when" check, and a commit message. Do not call a milestone done before its check passes on the owner's machine.
- **Small steps inside a milestone.** Claude gives a few files at a time, then waits for the owner to run them and report the result before continuing.
- **Debugging.** The owner pastes errors, logs, or workflow JSON; Claude finds the cause, explains it, and gives the fix.
- **Be honest about uncertainty.** If a site's email format or an API behavior is unknown, Claude says so and asks for a real sanitized sample before writing a parser.
- **Review before commit.** Claude checks diffs and workflow exports for secrets and clarity.
- Keep replies concise and practical. One question at a time.
- **Exception, 2026-12-27:** at the owner's request, the whole system (M0-M6 code) was written in one pass. Verification still happens milestone by milestone (section 12).

## 3. Constraints

- **Local-first.** LLM and embeddings via Ollama. No paid APIs in the core pipeline.
- **Hardware:** 8 GB VRAM GPU, 16 GB RAM. Use models up to about 8B parameters (default `qwen3:8b`). Embeddings on CPU or GPU, whichever is stable.
- **No ToS-violating scraping.** LinkedIn and Indeed prohibit scraping. Ingest only emails the owner already receives (job alerts), RSS where a site provides it, and content the owner pastes manually.
- **Privacy.** The real CV, tokens, and emails never go in the repo. `examples/` holds a fake sample CV and sample alert emails (sanitized). Real data lives in a gitignored `data/` folder. n8n workflow exports must have credentials stripped.
- **No invented facts in cover letters.** The generator may only use facts present in the structured CV profile. Enforced by design: the model selects CV bullets, code writes the letter.
- **Location filter:** Amman, Jordan only. Level: graduate/junior roles first.

## 4. Stack

| Part | Choice |
|---|---|
| Orchestration | n8n (Docker): Gmail polling and the daily schedule |
| LLM | Ollama, `qwen3:8b` (called with `think: false` and a JSON schema as `format`) |
| Embeddings | Ollama, `nomic-embed-text` (768 dims, with `search_query:` / `search_document:` prefixes). `bge-m3` (1024 dims, better for Arabic/English mix) stays an option: it needs a migration that changes `vector(768)`. Decide after the eval (M6) and record it here. |
| Scoring service | Python 3.13, FastAPI, psycopg 3, Pydantic 2 |
| Storage | Postgres 16 + pgvector (`pgvector/pgvector:pg16`) |
| Delivery | Telegram bot (BotFather); sending and button handling live in the service (long polling), so the token never enters n8n |
| Packaging | Docker Compose for postgres + service + n8n; Ollama runs on the host |

## 5. Architecture

```
Gmail alerts (label: job-alerts) -> n8n (01) -> POST /ingest/email -┐
Manual paste (scripts/add_job.py) -> POST /ingest/paste -----------┼-> extract (adapter or LLM) -> normalize -> dedupe -> Postgres
RSS feeds (future n8n flow) -> POST /ingest/batch ------------------┘
                                                      │
n8n (02, daily) -> POST /score/run: hard filters -> embedding sim -> LLM judgement (JSON) -> final score
               -> POST /digest/send -> Telegram (Apply / Skip) -> service polls button clicks -> feedback rows
```

n8n orchestrates. Python holds the matching logic so it can be unit-tested and evaluated outside n8n.

## 6. Data model

Source of truth: `db/migrations/001_init.sql`.

**jobs**: `id` uuid pk; `source` (linkedin | akhtaboot | indeed | bayt | opensooq | manual); `source_job_id`; `url`; `url_hash` unique (hash of the normalized URL, or of `dedupe_key` when there is no URL); `dedupe_key` (normalized company|title|location); `title`, `company`, `location`, `employment_type`; `description`; `description_is_full` bool; `posted_at`; `received_at`; `raw_email_id`; `status` (new | scored | **filtered** | sent | applied | skipped); `filter_reason`; `created_at`.

**cv_profile**: `id`, `version`, `structured` jsonb, `is_active` (one active row, enforced by a partial unique index), `created_at`. **cv_chunks**: `profile_id`, `section`, `text`, `embedding vector(768)`.

**scores**: `job_id`, `profile_id`, `embedding_sim`, `llm_score` (null if the LLM never produced valid JSON), `matched_skills`, `missing_skills`, `seniority_fit`, `location_ok`, `reasoning`, `final_score`, **`confidence`** (normal | low), `model`, `prompt_version`, `scored_at`; unique per (job, profile, prompt_version).

**feedback**: `job_id`, `action` (apply | skip | save | draft), `at`. **app_state**: key/value (Telegram update offset).

## 7. Normalized job schema (parser output)

Every source adapter returns a list of objects shaped like this. Missing values are `null`, never guessed. (`service/app/schemas.py: NormalizedJob`)

```json
{
  "source": "bayt",
  "source_job_id": null,
  "url": "https://...",
  "title": "Junior Backend Developer",
  "company": "Example Co",
  "location": "Amman, Jordan",
  "employment_type": null,
  "description": "text or snippet",
  "description_is_full": false,
  "posted_at": null,
  "raw_email_id": "gmail-message-id"
}
```

## 8. Sources (M1)

Rule: **inspect a real sample email from each source before writing its parser.** Email layouts change, so keep one adapter per source and a sanitized sample in `examples/emails/<source>/`.

Current state: **LinkedIn has an adapter** (`adapters/linkedin.py`, from one real alert). Every other email, and any LinkedIn email in which the adapter finds no jobs, goes through the generic LLM extractor (`extract.py`), which validates its output and drops any URL that does not literally appear in the email. The source is detected from the job URL domain, then the sender. Adapters are registered in `service/app/adapters/__init__.py`.

| Source | Planned ingestion | Notes / to verify |
|---|---|---|
| LinkedIn | Job alert emails via Gmail label | No scraping. Verified on one real alert (2026-12-27): title, company, location, workplace type and link; no description. Links carry personal tokens, so only `linkedin.com/jobs/view/<id>/` is stored. |
| Indeed | Job alert emails via Gmail label | Same limits as LinkedIn. Tracking URLs need normalizing before hashing (`normalize.py: TRACKING_PARAMS`; extend after inspecting a sample). |
| Bayt | Job alert emails; check whether Bayt offers RSS | Verify what the alert contains. |
| Akhtaboot | Job alert emails; check whether it offers RSS | Verify. A Jordan-focused source, likely high value. |
| OpenSooq | Unknown | A classifieds site; confirm whether it sends alerts or has a feed. If neither, use the manual paste path. |

**Snippet-only postings:** `description_is_full = false` when the description is under 500 characters. They are scored with lower confidence (x0.85) and the owner can paste the full text through the manual path with the same URL; that fills in the stored job and queues it for scoring again.

**Dedupe:** primary key `url_hash`; secondary check on `dedupe_key`, trusted only when company and location are both known.

## 9. Scoring design (M3)

1. **Hard filters:** location is Amman or unknown (bare "Jordan" counts as unknown); title does not look senior.
2. **Embedding similarity:** mean cosine of the 3 closest CV chunks (pgvector), mapped to 0-100 via `SIM_LOW=0.60`, `SIM_HIGH=0.80` (measured 2026-12-27 on invented postings; re-check with real labels).
3. **LLM judgement**, strict JSON, validated, retried once. On a second failure: `llm_score` is null, final = 0.6 x embedding score, confidence low.
4. **Final score** = `0.3 x embedding + 0.7 x LLM`, x0.85 for snippet-only jobs. Weights are tuned against the evaluation set, not guessed.

The model lists matched/missing skills first and gives the score last; code then checks them: matched skills must appear in both the job and the CV, missing ones only in the job.

Prompt version: `judge-v5`. Digest: top 10 unsent jobs with final score >= 50.

## 10. Evaluation (M6)

- The owner labels 30-50 real postings in `eval/labels.csv`: good / maybe / bad (the file ships with 6 fake rows).
- `eval/run_eval.py` compares embeddings only, LLM only, combined.
- Metrics: precision@5, Spearman rank correlation with the labels, JSON validity rate, good jobs wrongly removed by hard filters.
- Results table goes in the README.

## 11. Repo structure

```
job-hunt-assistant/
  README.md  SKILLS.md  docker-compose.yml  .env.example  .gitignore
  n8n/workflows/          # 01_gmail_ingest.json, 02_score_and_digest.json (credentials stripped)
  service/                # FastAPI scoring service
    Dockerfile  requirements.txt  requirements-dev.txt  pytest.ini
    app/                  # main, config, schemas, normalize, db, ollama, cv, extract, ingest,
                          # scoring, letter, digest, telegram, metrics, adapters/
    tests/
  db/migrations/001_init.sql
  scripts/                # ingest_cv.py, add_job.py
  examples/
    cv_sample.md
    emails/<source>/
  eval/
    labels.csv  run_eval.py  results.md (generated)
  data/                   # gitignored: real CV, real postings
```

## 12. Milestones and status

"Built" means the code exists and passed the automated tests described in the README. A milestone is **done** only when its check passes on the owner's machine.

| # | Milestone | Done when | Status |
|---|---|---|---|
| M0 | Scaffold: repo, Docker Compose (n8n + Postgres + service), Ollama models pulled, README | n8n opens, Postgres reachable, `ollama run qwen3:8b` answers, first commit pushed | **verified 2026-12-27**: postgres and service healthy, n8n 3.4.1 opens, /health shows database and ollama true; pushed to a private GitHub repository |
| M1 | Ingestion: Gmail label + generic extractor -> normalized jobs -> dedupe -> Postgres | A real alert from each source lands as clean rows; re-running creates no duplicates | partly verified: a fake HTML alert (4 jobs) and a pasted posting land as clean rows, resending creates no duplicates, and the 01 mapping + HTTP nodes ran in n8n with a fake Gmail item. One real LinkedIn alert (4 jobs) landed correctly through the live service. Gmail access verified: 10 real LinkedIn alerts were read with the saved read-only credential, and all jobs landed without duplicates. The 15-minute trigger was seen running by itself (no new email at the time). Not done: real alerts from Indeed, Bayt, Akhtaboot and OpenSooq |
| M2 | CV profile: structured profile + embedded CV chunks | Profile JSON looks correct on manual review | **verified 2026-12-27**: profile stored through the service and checked field by field against the real CV (known cosmetic issues: some category names listed as skills, a course listed under education) |
| M3 | Scoring: filters + embeddings + LLM JSON | Every stored job gets a validated score | **verified 2026-12-27 with fake and real jobs**: every stored job got a validated score or a filter reason, including 33 from real LinkedIn alerts. Calibration waits for real labels (M6) |
| M4 | Telegram delivery with Apply / Skip / Draft buttons | Daily digest arrives; button clicks write feedback rows | **verified 2026-12-27**: digests with fake and real jobs arrived in Telegram, and Apply / Skip / Draft letter wrote feedback rows. The schedule is active, but an automatic run has not been observed yet |
| M5 | Cover letter / gap summary on demand | Letter uses only CV facts; reviewed on 5 real jobs | partly verified: letters for 4 fake jobs contain only CV text. Not done: review on 5 real jobs |
| M6 | Evaluation and README results | Metrics table published | harness runs with the real models (6 fake labels, 6/6 valid JSON); not done: needs the owner's 30-50 labels |

## 13. Conventions

- Commits: small, imperative, one milestone concern each (`M1: add bayt email parser`).
- Branch per milestone is optional; `main` plus tags (`m1`, `m2`) is fine.
- Secrets only in `.env` (gitignored). `.env.example` lists variable names with no values.
- Every parser has at least one test using a sanitized sample email.
- Record decisions (embedding model choice, weights, schema changes) in the section they affect, with the date.

## 14. Decision log

- 2026-12-14: Working agreement changed. Claude writes the code, the owner pastes and runs it, Claude guides and explains. Section 2 rewritten.
- 2026-12-27: Whole system written in one pass at the owner's request, as a new folder `Job hunt assistant`. Verified with unit tests and an end-to-end test on Postgres 16 + pgvector using a fake Ollama; real model behaviour, Docker, n8n and Telegram are unverified.
- 2026-12-27: Telegram sending and button handling moved into the service (long polling) so the bot token stays out of n8n workflows. n8n keeps Gmail polling and the daily schedule.
- 2026-12-27: No per-source parsers written: no real sample emails exist yet. A generic LLM extractor with output validation covers all sources until samples arrive.
- 2026-12-27: Schema additions beyond the original draft: `jobs.dedupe_key`, `jobs.filter_reason`, status `filtered`, `scores.confidence`, `app_state`.
- 2026-12-27: Embedding default `nomic-embed-text` (768 dims). Revisit `bge-m3` after the eval.
- 2026-12-27: n8n pinned to 3.4.1 (first release n8n announced as stable v3, Dec 2026) via `scripts/make_env.ps1`. The two workflow JSON files were written without testing an import on v3; if node parameters differ, fix them in the n8n editor and re-export. `.env` is created by that script because tooling here cannot write `.env` files.
- 2026-12-27 (first run on the owner's machine, real models on the host): JSON schemas sent to Ollama now mark every field as required (nullable fields still accept null). Reason: with optional fields the real qwen3 skipped them and returned a CV profile without name, roles or education.
- 2026-12-27: CV profile gained `projects`; it was missing, so letters could not use projects. `years_experience` is now calculated in code from role dates (inclusive months, overlaps counted once) because small models are unreliable at date arithmetic. Repeated skills are removed.
- 2026-12-27: `SIM_LOW`/`SIM_HIGH` changed from 0.35/0.75 to 0.60/0.80. Reason: measured similarities were 0.60-0.68 for unrelated jobs and 0.69-0.77 for good ones, so unrelated jobs scored about 70/100. Based on 18 invented postings; provisional.
- 2026-12-27: `judge-v2`. Requirement-by-requirement instructions, seniority values defined, score written last, and matched/missing skills must share a word with the job text. Reason: v1 sometimes listed the whole CV as matched, used too_junior/too_senior backwards, and gave an unrelated analyst job 85. Weights 0.3/0.7 unchanged.
- 2026-12-27: Letters redesigned. The model now only chooses CV bullets and skills; code writes the letter with those bullets word for word. Reason: free-form letters kept presenting the posting's requirements as experience (e.g. OAuth and documentation in a project whose CV entry mentions neither). Prompt rules, number/phrase/tool checks and an LLM fact-check pass were each tried and each missed cases, so they were removed. Trade-off: plainer prose, no invented facts.
- 2026-12-27: Docker Desktop 4.103.0 and WSL 2 installed on the owner's machine. The stack started without changes to the Dockerfile, migration or OLLAMA_HOST.
- 2026-12-27: n8n 3.4.1 imports and runs both workflows with their existing node versions. Workflow 02 gained a "Run now (manual)" trigger (needed by `n8n execute`, useful for testing), and both files have fixed ids so re-importing updates instead of duplicating. The Gmail trigger itself is untested (needs a Google credential).
- 2026-12-27: Postgres is published on host port 5433 (`POSTGRES_HOST_PORT`), because the owner's native PostgreSQL 16 already uses 5432. Container-to-container traffic is unchanged.
- 2026-12-27: httpx request logging is off in the service, because its INFO lines contain full Telegram URLs and therefore the bot token. Found before the first start with a token, so nothing leaked.
- 2026-12-27: Commits carry no AI co-author lines (owner's decision) and use the owner's GitHub no-reply address.
- 2026-12-27: First per-source parser (LinkedIn), written against a real sanitized alert. Reason: on that email the LLM extractor missed 1 of 4 jobs, took 35 s and kept links with personal tokens; the parser finds all 4 in under 0.1 s. It falls back to the LLM if it finds nothing.
- 2026-12-27: Pasting the full text of a job known only from a snippet now updates that job and scores it again. Before, the paste was dropped as a duplicate, so LinkedIn jobs could never get a full description.
- 2026-12-27: The Gmail trigger now has a search filter (LinkedIn's alert sender or the `job-alerts` label) and includes read emails. Reason: its empty filter would have sent every inbox email to the extractor, and n8n skips read emails by default.
- 2026-12-27: `judge-v3`. A matched skill must now also be in the CV, otherwise it is moved to missing, and word matching no longer treats "java" as "javascript". Reason: on a real posting the model claimed Java, which the CV does not have.
- 2026-12-27: Gmail OAuth uses a read-only scope. The Google app is in "Testing" because publishing requires a homepage and privacy page, so the credential expires after 7 days and must be reconnected in n8n until the app is published.
- 2026-12-27: Digest schedule changed from 08:00 to every 30 minutes between 09:00 and 23:30 with `once_per_day`. Reason: the owner's PC is off at 08:00, and n8n does not catch up on missed runs. The date of the last digest is kept in `app_state`.
- 2026-12-27: Repository made public after a scan of the full history (no secrets, CV details or personal email content).
- 2026-12-27: Reading 60 real LinkedIn alerts (14 days, 166 distinct jobs) exposed four problems, all fixed: (1) emails posted together deadlocked in Postgres, so saves now take an advisory lock, and the n8n node sends one at a time with retries; (2) the model could write endless lists until the timeout, so answers are capped (`num_predict`), skill lists hold at most 15 items, and retries use temperature 0.4; (3) `judge-v4`: accidental word matches ("on" in On-site, company names) no longer count, and a matched skill needs all its words in the CV; (4) digest size raised from 5 to 10 at the owner's request.
- 2026-12-27: PRIVACY.md added so the Google app can be published, which should end the 7-day credential expiry.
- 2026-12-27: Google app published (unverified, personal use) and Gmail reconnected. The new credential reads Gmail, is read-only, and Google reports no refresh-token expiry for it. Final proof is that it still works after 2027-01-03.
- 2026-12-28: Nothing ran after the PC was turned on. Docker Desktop had been first started from inside a packaged app, so Windows kept its data and its startup entry in that app's private area and never started it at sign-in. Fixed by backing up Postgres and n8n (restore tested), starting Docker normally, and restoring; row counts match and the startup entry is now visible to Windows. A real restart has not been tested yet.
- 2026-12-28: Prepared applications added after the owner pointed out that ranking alerts they already receive saves little work. Apply now prepares a letter, form answers and (if the posting gives an address) an unsent email with the CV; a separate "I applied" button records it, because Apply used to mark a job as applied without doing anything. Nothing is submitted automatically: LinkedIn forbids it, and wrong form answers would go out in the owner's name. The bot also accepts pasted postings.
- 2026-12-28: Letters always include at least one fact from a real job; the model had chosen only projects.
- 2026-12-28: First real full description (pasted by the owner through Telegram) and CV PDF processed; the letter contained only CV text. `judge-v5`: the model claimed the candidate lacked Git, SQL and Linux although the CV lists them, so code now matches CV skills against the posting first, tells the model, and removes sentences that contradict it. Soft skills and CV languages no longer appear as gaps, and the list is labelled "Not in your CV".
