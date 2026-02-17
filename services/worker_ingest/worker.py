import os
import time
import psycopg2
from psycopg2.extras import RealDictCursor
import uuid
from pathlib import Path
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
load_dotenv()

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": int(os.getenv("DB_PORT", "5432")),
    "dbname": os.getenv("DB_NAME", "ragnotes"),
    "user": os.getenv("DB_USER", "postgres"),
    "password": os.getenv("DB_PASSWORD", "postgres"),
}

print("[worker] DB_CONFIG:", DB_CONFIG)

POLL_SECONDS = int(os.getenv("POLL_SECONDS", "3"))


def fetch_next_job(conn):
    """
    Atomically claim a queued ingest job.
    Uses SELECT ... FOR UPDATE SKIP LOCKED so multiple workers can run safely.
    """
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute(
            """
            SELECT id, document_id
            FROM jobs
            WHERE job_type = 'ingest'
              AND status = 'queued'
            ORDER BY created_at ASC
            LIMIT 1
            FOR UPDATE SKIP LOCKED
            """
        )
        row = cur.fetchone()
        return row


def update_job_status(conn, job_id: str, status: str, error_message: str | None = None):
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE jobs
            SET status = %s,
                error_message = %s,
                updated_at = NOW()
            WHERE id = %s
            """,
            (status, error_message, job_id),
        )


def update_document_status(conn, document_id: int, status: str):
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE documents
            SET status = %s,
                updated_at = NOW()
            WHERE id = %s
            """,
            (status, document_id),
        )


def process_document(document_id: str):
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()

    try:
        cur.execute(
            "SELECT owner_id, file_path FROM documents WHERE id = %s",
            (document_id,),
        )
        row = cur.fetchone()
        if not row:
            raise Exception(f"Document not found: {document_id}")

        owner_id, file_path = row
        if not file_path:
            raise Exception(f"Missing file_path for document: {document_id}")

        pdf_path = Path(file_path)
        if not pdf_path.exists():
            raise Exception(f"PDF not found on disk: {pdf_path.resolve()}")

        # Idempotency
        cur.execute("DELETE FROM document_chunks WHERE document_id = %s", (document_id,))

        chunk_size = 1200
        overlap = 200

        reader = PdfReader(str(pdf_path))
        buffer = ""
        chunk_index = 0

        for page in reader.pages:
            t = (page.extract_text() or "").strip()
            if not t:
                continue

            buffer += ("\n" + t) if buffer else t

            while len(buffer) >= chunk_size:
                chunk = buffer[:chunk_size].strip()
                if chunk:
                    embedding = model.encode(chunk, normalize_embeddings=True).tolist()
                    cur.execute(
                        """
                        INSERT INTO document_chunks (id, owner_id, document_id, chunk_index, content, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        (str(uuid.uuid4()), owner_id, document_id, chunk_index, chunk, embedding),
                    )
                    chunk_index += 1

                buffer = buffer[chunk_size - overlap :]

        # tail insert happens ONCE, after all pages are processed
        tail = buffer.strip()
        if tail:
            embedding = model.encode(tail, normalize_embeddings=True).tolist()
            cur.execute(
                """
                INSERT INTO document_chunks (id, owner_id, document_id, chunk_index, content, embedding)
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (str(uuid.uuid4()), owner_id, document_id, chunk_index, tail, embedding),
            )
            chunk_index += 1

        if chunk_index == 0:
            raise Exception("No extractable text in PDF (scanned/image-only PDF maybe)")

        conn.commit()
        print(f"[worker] Stored {chunk_index} chunks for document_id={document_id}")

    finally:
        cur.close()
        conn.close()


def main():
    print("[worker] starting worker_ingest...")
    conn = psycopg2.connect(**DB_CONFIG)
    conn.autocommit = False  # we want transactions for SKIP LOCKED

    try:
        while True:
            try:
                # Start a transaction implicitly
                job = fetch_next_job(conn)

                if not job:
                    conn.rollback()
                    print("[worker] No queued jobs; sleeping...")
                    time.sleep(POLL_SECONDS)
                    continue

                job_id = job["id"]
                document_id = job["document_id"]

                print(f"[worker] Claimed job_id={job_id} document_id={document_id}")

                update_job_status(conn, job_id, "processing")
                update_document_status(conn, document_id, "processing")
                conn.commit()

                # Do the work (outside the claim transaction)
                process_document(document_id)

                # Mark complete
                update_job_status(conn, job_id, "completed")
                update_document_status(conn, document_id, "completed")
                conn.commit()

                print(f"[worker] Completed job_id={job_id}")

            except Exception as e:
                conn.rollback()
                # If we already know the job_id, mark as failed
                try:
                    if "job_id" in locals():
                        update_job_status(conn, job_id, "failed", str(e))
                        if "document_id" in locals():
                            update_document_status(conn, document_id, "failed")
                        conn.commit()
                except Exception:
                    conn.rollback()

                print(f"[worker] ERROR: {e}")
                time.sleep(POLL_SECONDS)

    finally:
        conn.close()


if __name__ == "__main__":
    main()
