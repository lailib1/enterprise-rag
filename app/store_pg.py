"""pgvector 向量库：PostgreSQL + vector 扩展。"""

import psycopg
from pgvector.psycopg import register_vector

from config import EMBED_DIM, PG_DSN


def _conn(register=True):
    conn = psycopg.connect(PG_DSN)
    if register:
        register_vector(conn)
    return conn


def init():
    # 首次初始化时 vector 类型尚不存在，先建扩展再允许注册
    with _conn(register=False) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute(
            f"""CREATE TABLE IF NOT EXISTS chunks (
                id TEXT PRIMARY KEY,
                doc TEXT,
                title TEXT,
                content TEXT,
                embedding vector({EMBED_DIM})
            )"""
        )


def clear():
    with _conn() as conn:
        conn.execute("DELETE FROM chunks")


def upsert(chunks):
    with _conn() as conn:
        with conn.cursor() as cur:
            for c in chunks:
                cur.execute(
                    """INSERT INTO chunks (id, doc, title, content, embedding)
                       VALUES (%s, %s, %s, %s, %s)
                       ON CONFLICT (id) DO UPDATE SET
                         doc = EXCLUDED.doc, title = EXCLUDED.title,
                         content = EXCLUDED.content, embedding = EXCLUDED.embedding""",
                    (c["id"], c["doc"], c["title"], c["content"], c["embedding"]),
                )


def vector_search(qvec, k=12):
    with _conn() as conn:
        rows = conn.execute(
            """SELECT id, doc, title, content, 1 - (embedding <=> %s::vector) AS score
               FROM chunks ORDER BY embedding <=> %s::vector LIMIT %s""",
            (qvec, qvec, k),
        ).fetchall()
    return [
        {"id": r[0], "doc": r[1], "title": r[2], "content": r[3], "score": float(r[4])}
        for r in rows
    ]


def all_chunks():
    with _conn() as conn:
        rows = conn.execute("SELECT id, doc, title, content FROM chunks").fetchall()
    return [{"id": r[0], "doc": r[1], "title": r[2], "content": r[3]} for r in rows]
