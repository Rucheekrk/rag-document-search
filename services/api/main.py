from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse
import uuid
import psycopg2
from pathlib import Path
import shutil
import requests
from fastapi.concurrency import run_in_threadpool
from sentence_transformers import SentenceTransformer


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
            SELECT chunk_index, content
            FROM document_chunks
            WHERE document_id = %s AND embedding IS NOT NULL
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (document_id, qvec, top_k),
        )
        rows = cur.fetchall()
        sources = [r[1] for r in rows]
    else:
        cur.execute(
            """
            SELECT content
            FROM document_chunks
            WHERE embedding IS NOT NULL
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (qvec, top_k),
        )
        rows = cur.fetchall()
        sources = [r[0] for r in rows]

    cur.close()
    conn.close()

    context = "\n\n".join(sources)

    prompt = f"""
You are a helpful assistant.
Answer ONLY using the context below.
If answer not found, say: I don't know based on the provided documents.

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
            "stream": False
        },
    )

    answer_text = response.json()["response"]

    return {
        "question": q,
        "answer": answer_text,
    }
