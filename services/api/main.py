from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import uuid
import psycopg2

app = FastAPI(title="RAG Document Search API")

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

    conn = get_conn()
    cur = conn.cursor()

    cur.execute(
        """
        INSERT INTO documents (id, owner_id, source_type, title, status)
        VALUES (%s, %s, 'pdf', %s, 'queued')
        """,
        (document_id, owner_id, file.filename),
    )

    cur.execute(
        """
        INSERT INTO jobs (id, owner_id, document_id, job_type, status)
        VALUES (%s, %s, %s, 'ingest', 'queued')
        """,
        (job_id, owner_id, document_id),
    )

    conn.commit()
    cur.close()
    conn.close()

    return {
        "document_id": document_id,
        "job_id": job_id,
        "status": "queued",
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

