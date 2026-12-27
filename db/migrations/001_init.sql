-- 001_init.sql: schema for the job-hunt assistant.
-- Runs automatically the FIRST time the Postgres volume is created
-- (docker-entrypoint-initdb.d). To re-run it, recreate the volume:
--   docker compose down -v && docker compose up -d      (this deletes all data!)

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS jobs (
    id                   uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    source               text NOT NULL
                         CHECK (source IN ('linkedin','akhtaboot','indeed','bayt','opensooq','manual')),
    source_job_id        text,
    url                  text,
    url_hash             text NOT NULL UNIQUE,   -- hash of the normalized URL (or of dedupe_key if no URL)
    dedupe_key           text NOT NULL,          -- normalized company|title|location, catches cross-source duplicates
    title                text NOT NULL,
    company              text,
    location             text,
    employment_type      text,
    description          text NOT NULL DEFAULT '',
    description_is_full  boolean NOT NULL DEFAULT false,
    posted_at            timestamptz,
    received_at          timestamptz NOT NULL DEFAULT now(),
    raw_email_id         text,
    status               text NOT NULL DEFAULT 'new'
                         CHECK (status IN ('new','scored','filtered','sent','applied','skipped')),
    filter_reason        text,                   -- why a job was filtered out (status = 'filtered')
    created_at           timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS jobs_dedupe_key_idx ON jobs (dedupe_key);
CREATE INDEX IF NOT EXISTS jobs_status_idx ON jobs (status);

CREATE TABLE IF NOT EXISTS cv_profile (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    version     integer NOT NULL,
    structured  jsonb NOT NULL,
    is_active   boolean NOT NULL DEFAULT true,
    created_at  timestamptz NOT NULL DEFAULT now()
);
-- At most one active profile at a time.
CREATE UNIQUE INDEX IF NOT EXISTS cv_profile_one_active ON cv_profile (is_active) WHERE is_active;

-- 768 dimensions = nomic-embed-text. If you switch embedding model (e.g. bge-m3 = 1024),
-- add a new migration that changes this column and re-ingest the CV.
CREATE TABLE IF NOT EXISTS cv_chunks (
    id          bigserial PRIMARY KEY,
    profile_id  uuid NOT NULL REFERENCES cv_profile(id) ON DELETE CASCADE,
    section     text NOT NULL,
    text        text NOT NULL,
    embedding   vector(768) NOT NULL
);
CREATE INDEX IF NOT EXISTS cv_chunks_profile_idx ON cv_chunks (profile_id);

CREATE TABLE IF NOT EXISTS scores (
    id             bigserial PRIMARY KEY,
    job_id         uuid NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    profile_id     uuid NOT NULL REFERENCES cv_profile(id) ON DELETE CASCADE,
    embedding_sim  double precision,
    llm_score      integer CHECK (llm_score BETWEEN 0 AND 100),  -- NULL when the LLM output stayed invalid
    matched_skills jsonb NOT NULL DEFAULT '[]',
    missing_skills jsonb NOT NULL DEFAULT '[]',
    seniority_fit  text,
    location_ok    boolean,
    reasoning      text,
    final_score    double precision NOT NULL,
    confidence     text NOT NULL DEFAULT 'normal' CHECK (confidence IN ('normal','low')),
    model          text NOT NULL,
    prompt_version text NOT NULL,
    scored_at      timestamptz NOT NULL DEFAULT now(),
    UNIQUE (job_id, profile_id, prompt_version)
);
CREATE INDEX IF NOT EXISTS scores_final_idx ON scores (final_score DESC);

CREATE TABLE IF NOT EXISTS feedback (
    id      bigserial PRIMARY KEY,
    job_id  uuid NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    action  text NOT NULL CHECK (action IN ('apply','skip','save','draft')),
    at      timestamptz NOT NULL DEFAULT now()
);

-- Small key/value table, used to remember the Telegram update offset across restarts.
CREATE TABLE IF NOT EXISTS app_state (
    key    text PRIMARY KEY,
    value  text NOT NULL
);
