-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Documents table: one row per PDF or URL
CREATE TABLE documents (
  id UUID PRIMARY KEY,
  owner_id TEXT NOT NULL,
  source_type TEXT NOT NULL,      -- pdf | url
  source_url TEXT,
  title TEXT,
  status TEXT NOT NULL DEFAULT 'queued',
  created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Jobs table: track async ingestion work
CREATE TABLE jobs (
  id UUID PRIMARY KEY,
  owner_id TEXT NOT NULL,
  document_id UUID REFERENCES documents(id) ON DELETE CASCADE,
  job_type TEXT NOT NULL,         -- ingest | summarize
  status TEXT NOT NULL DEFAULT 'queued',
  error TEXT,
  created_at TIMESTAMPTZ DEFAULT NOW(),
  updated_at TIMESTAMPTZ DEFAULT NOW()
);

