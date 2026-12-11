"""FastAPI 服务：入库、问答、健康检查。"""

from fastapi import FastAPI
from pydantic import BaseModel

from app import storage
from app.rag import ask
from app.seed import seed_docs

app = FastAPI(title="企业知识库 RAG", version="0.1.0")


class AskIn(BaseModel):
    question: str
    mode: str = "hybrid"  # hybrid | bm25


@app.on_event("startup")
def startup():
    storage.init()


@app.get("/api/health")
def health():
    return {"status": "ok", "chunks": len(storage.all_chunks())}


@app.post("/api/ingest")
def ingest():
    return seed_docs(reset=True)


@app.post("/api/ask")
def ask_question(body: AskIn):
    return ask(body.question, mode=body.mode)


@app.get("/api/stats")
def stats():
    chunks = storage.all_chunks()
    docs = sorted({c["doc"] for c in chunks})
    return {"chunks": len(chunks), "docs": docs}
