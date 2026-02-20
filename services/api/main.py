from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse
import uuid
import psycopg2
from pathlib import Path
import shutil
import requests
from fastapi.concurrency import run_in_threadpool
from sentence_transformers import SentenceTransformer
from fastapi.responses import StreamingResponse
import json
import time


model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

app = FastAPI(title="RAG Document Search API")

REPO_ROOT = Path(__file__).resolve().parents[2]  # services/api/main.py -> repo root
UPLOAD_DIR = REPO_ROOT / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

DB_CONFIG = {
    "host": "localhost",
    "port": 5432,
    "dbname": "ragnotes",
    "user": "postgres",
    "password": "postgres",
}

def get_conn():
    return psycopg2.connect(**DB_CONFIG)

def get_owner_id():
    # later: Cognito / JWT
    return "local-user"

def insert_document_and_job(document_id, job_id, owner_id, file_path, filename):
    conn = get_conn()
    cur = conn.cursor()

    cur.execute(
        """
        INSERT INTO documents (id, owner_id, source_type, source_url, file_path, title, status)
        VALUES (%s, %s, 'pdf', NULL, %s, %s, 'queued')
        """,
        (document_id, owner_id, str(file_path), filename),
    )

    cur.execute(
        """
        INSERT INTO jobs (id, owner_id, document_id, job_type, status, error_message)
        VALUES (%s, %s, %s, 'ingest', 'queued', NULL)
        """,
        (job_id, owner_id, document_id),
    )

    conn.commit()
    cur.close()
    conn.close()


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/documents")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        return JSONResponse(
            status_code=400,
            content={"error": "Only PDF files allowed"},
        )

    document_id = str(uuid.uuid4())
    job_id = str(uuid.uuid4())
    owner_id = get_owner_id()

    # Save to disk
    file_path = UPLOAD_DIR / f"{document_id}.pdf"
    with file_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    await run_in_threadpool(
    insert_document_and_job,
    document_id,
    job_id,
    owner_id,
    file_path,
    file.filename,
)

    return {
        "document_id": document_id,
        "job_id": job_id,
        "status": "queued",
        "file_path": str(file_path),
    }


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    conn = get_conn()
    cur = conn.cursor()

    cur.execute(
        """
        SELECT id, document_id, job_type, status, created_at
        FROM jobs
        WHERE id = %s
        """,
        (job_id,),
    )

    row = cur.fetchone()
    cur.close()
    conn.close()

    if not row:
        raise HTTPException(status_code=404, detail="Job not found")

    return {
        "job_id": row[0],
        "document_id": row[1],
        "job_type": row[2],
        "status": row[3],
        "created_at": row[4].isoformat(),
    }


@app.get("/search")
def search_chunks(
    q: str = Query(..., min_length=1),
    document_id: str | None = None,
    limit: int = 5,
):
    conn = get_conn()
    cur = conn.cursor()

    if document_id:
        cur.execute(
            """
            SELECT chunk_index, content
            FROM document_chunks
            WHERE document_id = %s
              AND content ILIKE %s
            ORDER BY chunk_index
            LIMIT %s
            """,
            (document_id, f"%{q}%", limit),
        )
    else:
        cur.execute(
            """
            SELECT document_id, chunk_index, content
            FROM document_chunks
            WHERE content ILIKE %s
            ORDER BY created_at DESC
            LIMIT %s
            """,
            (f"%{q}%", limit),
        )

    rows = cur.fetchall()
    cur.close()
    conn.close()

    return {
        "query": q,
        "count": len(rows),
        "results": [
            {
                "chunk_index": r[0] if document_id else r[1],
                "content": r[-1],
            }
            for r in rows
        ],
    }


@app.get("/search_semantic")
def search_semantic(
    q: str = Query(..., min_length=1),
    document_id: str | None = None,
    limit: int = 5,
):
    qvec = model.encode(q, normalize_embeddings=True).tolist()

    conn = get_conn()
    cur = conn.cursor()

    if document_id:
        cur.execute(
            """
            SELECT chunk_index, content
            FROM document_chunks
            WHERE document_id = %s AND embedding IS NOT NULL
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (document_id, qvec, limit),
        )
        rows = cur.fetchall()
        results = [{"chunk_index": r[0], "content": r[1]} for r in rows]
    else:
        cur.execute(
            """
            SELECT document_id, chunk_index, content
            FROM document_chunks
            WHERE embedding IS NOT NULL
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (qvec, limit),
        )
        rows = cur.fetchall()
        results = [{"document_id": r[0], "chunk_index": r[1], "content": r[2]} for r in rows]

    cur.close()
    conn.close()

    return {"query": q, "count": len(results), "results": results}


@app.get("/answer")
def answer(
    q: str = Query(..., min_length=1),
    document_id: str | None = None,
    top_k: int = 5,
):
    qvec = model.encode(q, normalize_embeddings=True).tolist()

    conn = get_conn()
    cur = conn.cursor()

    if document_id:
        cur.execute(
            """
            SELECT document_id, chunk_index, content
            FROM document_chunks
            WHERE document_id = %s AND embedding IS NOT NULL
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (document_id, qvec, top_k),
        )
    else:
        cur.execute(
            """
            SELECT document_id, chunk_index, content
            FROM document_chunks
            WHERE embedding IS NOT NULL
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (qvec, top_k),
        )

    rows = cur.fetchall()
    cur.close()
    conn.close()

    sources = [
        {"document_id": str(r[0]), "chunk_index": int(r[1]), "content": r[2]} for r in rows ]

    context = "\n\n".join(
        [
            f"[Source {i+1} | doc={s['document_id']} chunk={s['chunk_index']}]\n{s['content']}"
            for i, s in enumerate(sources)
        ]
    )

    prompt = f"""Answer ONLY using the context below.
When you use a fact, cite it like [Source 1], [Source 2], etc.
If the answer is not in the context, say: I don't know based on the provided documents.

Question:
{q}

Context:
{context}

Answer:
"""
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3.2",
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.2, "num_predict": 250},
        },
        timeout=600,
    )

    answer_text = response.json()["response"]

    return {
        "question": q,
        "answer": answer_text,
        "citations": [
            {"document_id": s["document_id"], "chunk_index": s["chunk_index"]}
            for s in sources
        ],
    }


@app.get("/answer_stream")
def answer_stream(
    q: str = Query(..., min_length=1),
    document_id: str | None = None,
    top_k: int = 5,
):
    # Convert user query into embedding vector
    # This will be used for semantic similarity search in pgvector
    qvec = model.encode(q, normalize_embeddings=True).tolist()

    # Connect to database
    conn = get_conn()
    cur = conn.cursor()

    # Retrieve top-k most semantically similar chunks
    if document_id:
        # Restrict search to a specific document
        cur.execute(
            """
            SELECT document_id, chunk_index, content
            FROM document_chunks
            WHERE document_id = %s AND embedding IS NOT NULL
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (document_id, qvec, top_k),
        )
    else:
        # Search across all documents
        cur.execute(
            """
            SELECT document_id, chunk_index, content
            FROM document_chunks
            WHERE embedding IS NOT NULL
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (qvec, top_k),
        )

    rows = cur.fetchall()
    cur.close()
    conn.close()

    # Structure retrieved chunks with metadata (for traceability)
    sources = [
        {"document_id": str(r[0]), "chunk_index": int(r[1]), "content": r[2]}
        for r in rows
    ]

    # Build context block with citation markers
    context = "\n\n".join(
        [
            f"[Source {i+1} | doc={s['document_id']} chunk={s['chunk_index']}]\n{s['content']}"
            for i, s in enumerate(sources)
        ]
    )

    # Construct RAG prompt (LLM constrained to provided context)
    prompt = f"""Answer ONLY using the context.
If not found, say: I don't know based on the provided documents.

Question:
{q}

Context:
{context}

Answer:
"""

    # Streaming generator function
    # This yields incremental tokens back to the client
    def gen():
        # Send citations first (so frontend can render references immediately)
        yield (json.dumps({
            "type": "citations",
            "data": [
                {"document_id": s["document_id"], "chunk_index": s["chunk_index"]}
                for s in sources
            ]
        }) + "\n")

        # Call Ollama with streaming enabled
        r = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "llama3.2",
                "prompt": prompt,
                "stream": True,
                "options": {"temperature": 0.2, "num_predict": 250},
            },
            stream=True,
            timeout=600,
        )

        # Yield tokens as they arrive
        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
            obj = json.loads(line)

            # Each chunk of generated text
            if "response" in obj and obj["response"]:
                yield (json.dumps({"type": "token", "data": obj["response"]}) + "\n")

            # Stop when generation finishes
            if obj.get("done"):
                yield (json.dumps({"type": "done"}) + "\n")
                break

    # Return streaming response (NDJSON format)
    return StreamingResponse(gen(), media_type="application/x-ndjson")


@app.get("/evaluate")
def evaluate(
    q: str = Query(..., min_length=1),
    document_id: str | None = None,
    top_k: int = 5,
):
    # Start overall timer
    t0 = time.perf_counter()

    # Measure embedding time
    qvec = model.encode(q, normalize_embeddings=True).tolist()
    t1 = time.perf_counter()

    # Measure retrieval time
    conn = get_conn()
    cur = conn.cursor()

    if document_id:
        cur.execute(
            """
            SELECT document_id, chunk_index, content
            FROM document_chunks
            WHERE document_id = %s AND embedding IS NOT NULL
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (document_id, qvec, top_k),
        )
    else:
        cur.execute(
            """
            SELECT document_id, chunk_index, content
            FROM document_chunks
            WHERE embedding IS NOT NULL
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (qvec, top_k),
        )

    rows = cur.fetchall()
    cur.close()
    conn.close()
    t2 = time.perf_counter()

    # Build prompt (for token size estimation)
    sources = [{"document_id": str(r[0]), "chunk_index": int(r[1]), "content": r[2]} for r in rows]
    context = "\n\n".join([s["content"] for s in sources])
    prompt = f"Question:\n{q}\n\nContext:\n{context}\n\nAnswer:\n"
    t3 = time.perf_counter()

    # Measure generation time
    r = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3.2",
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.2, "num_predict": 200},
        },
        timeout=600,
    )
    answer_text = r.json().get("response", "")
    t4 = time.perf_counter()

    # Return performance metrics
    return {
        "query": q,
        "top_k": top_k,
        "num_chunks_used": len(sources),
        "latency_ms": {
            "embed": round((t1 - t0) * 1000, 2),
            "retrieve": round((t2 - t1) * 1000, 2),
            "prompt_build": round((t3 - t2) * 1000, 2),
            "generate": round((t4 - t3) * 1000, 2),
            "total": round((t4 - t0) * 1000, 2),
        },
        "answer_chars": len(answer_text),
    }

