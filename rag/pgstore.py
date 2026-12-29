"""pgvector store: create the policy_chunks table and store/retrieve vectors.

Table shape (from the plan):
    policy_chunks(
        id          UUID PK,
        policy_id   TEXT,          -- e.g. "POL-07"
        text        TEXT,          -- the chunk text
        vector      vector(384),   -- bge-small dimension
        category_hint TEXT        -- carried through from the chunker
    )

Why a plain table + a cosine operator rather than a dedicated extension?
  pgvector gives us the `vector(384)` type and the `<=>` cosine-distance
  operator for free. A normal B-tree/ivfflat index on the column makes the
  top-k search fast at scale; for our ~15 chunks a sequential scan is fine but
  we create the ivfflat index anyway so the code is correct when the corpus
  grows. (ivfflat needs a fair number of lists relative to rows — we set
  lists=1 as a placeholder that's safe for tiny data.)
"""
import uuid
import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector

# Connection target. Kept as module constants so build_index.py and the
# retrieval eval can share one source of truth.
DB_DSN = "host=127.0.0.1 port=5432 user=postgres password=postgres dbname=copilot"
DIM = 384  # must match the embedder's model output dimension


def get_conn():
    """Open a connection and register the pgvector type adapter.

    `register_vector(conn)` teaches psycopg how to bind Python lists as the
    `vector` type and read them back — without it the SQL for vectors fails.
    """
    conn = psycopg.connect(DB_DSN)
    register_vector(conn)
    return conn


def create_table(conn):
    conn.execute("create extension if not exists vector")
    conn.execute(
        f"""
        create table if not exists policy_chunks (
            id            uuid primary key,
            policy_id     text not null,
            text          text not null,
            category_hint text,
            vector        vector({DIM}) not null
        )
        """
    )
    # ivfflat: `lists` is the number of inverted clusters. It's a performance
    # knob, not a correctness one — recall is unchanged, only speed. lists=1
    # is safe for a handful of rows; raise it once the corpus is big.
    conn.execute(
        """
        create index if not exists policy_chunks_vector_idx
        on policy_chunks using ivfflat (vector vector_cosine_ops) with (lists = 1)
        """
    )
    conn.commit()


def upsert_chunks(chunks: list[dict], vectors: list[list[float]]):
    """Idempotent replace: drop all rows, insert the fresh set.

    We deliberately `delete` then `insert` rather than update-merge, because
    the build is all-or-nothing — a partial rebuild would leave stale vectors
    that silently change recall. `build_index.py` wraps this in a transaction.

    Note: vectors must be `pgvector.Vector`, not raw lists — psycopg's
    `register_vector()` only registers dumpers for the Vector class and
    numpy arrays. A bare list falls back to `float8[]` and Postgres has no
    `<=>` operator for it.
    """
    conn = get_conn()
    try:
        create_table(conn)
        conn.execute("delete from policy_chunks")
        for chunk, vec in zip(chunks, vectors):
            conn.execute(
                """
                insert into policy_chunks (id, policy_id, text, category_hint, vector)
                values (%s, %s, %s, %s, %s)
                """,
                [str(uuid.uuid4()), chunk["policy_id"], chunk["text"],
                 chunk["category_hint"], Vector(vec)],
            )
        conn.commit()
    finally:
        conn.close()


def search(query_text: str, k: int = 3) -> list[dict]:
    """Retrieve the k most similar chunks. Returns dicts with:
        policy_id, text, category_hint, score  (score = cosine SIMILARITY, 0..1)

    Note the sign flip: pgvector's `<=>` returns cosine *distance* (lower is
    better), so we convert to similarity = 1 - distance for readability and to
    match what the eval expects.
    """
    from .embedder import embed_query

    qv = Vector(embed_query(query_text))
    conn = get_conn()
    try:
        rows = conn.execute(
            """
            select policy_id, text, category_hint,
                   1 - (vector <=> %s) as score
            from policy_chunks
            order by vector <=> %s
            limit %s
            """,
            [qv, qv, k],
        ).fetchall()
        return [
            {
                "policy_id": r[0],
                "text": r[1],
                "category_hint": r[2],
                "score": float(r[3]),
            }
            for r in rows
        ]
    finally:
        conn.close()
