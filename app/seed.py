"""知识库入库：读取 data/docs/*.md → 切块 → Embedding → 写入存储。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import storage
from app.chunking import chunk_text
from app.embeddings import embed_texts
from config import DOCS_DIR


def load_docs():
    docs = []
    for path in sorted(Path(DOCS_DIR).glob("*.md")):
        text = path.read_text(encoding="utf-8")
        first = text.strip().splitlines()[0] if text.strip() else path.stem
        title = first.lstrip("# ").strip() if first.startswith("#") else path.stem
        docs.append((path.stem, title, text))
    return docs


def seed_docs(reset=True):
    docs = load_docs()
    chunks = []
    for doc, title, text in docs:
        chunks.extend(chunk_text(text, doc, title))
    if not chunks:
        return {"docs": 0, "chunks": 0}
    vectors = embed_texts([c["content"] for c in chunks])
    for c, vec in zip(chunks, vectors):
        c["embedding"] = vec
    if reset:
        storage.clear()
    storage.upsert(chunks)
    return {"docs": len(docs), "chunks": len(chunks)}


if __name__ == "__main__":
    print(seed_docs())
