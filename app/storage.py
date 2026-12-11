"""存储分发：PG_DSN 配置则用 pgvector，否则用内存向量库。"""

from config import USE_PG

if USE_PG:
    from app.store_pg import (all_chunks, clear, init, upsert,  # noqa: F401
                              vector_search)
else:
    from app.store_mem import (all_chunks, clear, upsert,  # noqa: F401
                               vector_search)

    def init():
        pass
