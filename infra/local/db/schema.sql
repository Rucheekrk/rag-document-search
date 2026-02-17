-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Documents table: one row per PDF or URL
CREATE TABLE IF NOT EXISTS documents (
  id UUID PRIMARY KEY,
  owner_id TEXT NOT NULL,
  source_type TEXT NOT NULL,      -- pdf | url
  source_url TEXT,               -- for url sources or optional original location
  file_path TEXT,                -- local path for uploaded PDFs (Phase 1)
  title TEXT,
  status TEXT NOT NULL DEFAULT 'queued',
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Jobs table: track async ingestion work
CREATE TABLE IF NOT EXISTS jobs (
  id UUID PRIMARY KEY,
  owner_id TEXT NOT NULL,
  document_id UUID REFERENCES documents(id) ON DELETE CASCADE,
  job_type TEXT NOT NULL,         -- ingest | summarize
  status TEXT NOT NULL DEFAULT 'queued',
  error_message TEXT,             -- store failure reason
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS jobs_status_type_idx
  ON jobs (status, job_type, created_at);

CREATE INDEX IF NOT EXISTS documents_owner_idx
  ON documents (owner_id, created_at);

-- Chunks table: store extracted text chunks for retrieval
CREATE TABLE IF NOT EXISTS document_chunks (
  id UUID PRIMARY KEY,
  owner_id TEXT NOT NULL,
  document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  chunk_index INT NOT NULL,
  content TEXT NOT NULL,
  embedding VECTOR(1536),
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS document_chunks_document_id_idx
  ON document_chunks (document_id);
  
CREATE INDEX IF NOT EXISTS document_chunks_embedding_idx
  ON document_chunks
  USING ivfflat (embedding vector_cosine_ops)
  WITH (lists = 100);

