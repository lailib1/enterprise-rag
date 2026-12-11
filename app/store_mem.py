"""内存向量库（JSON 持久化）：无数据库时也能完整跑通检索链路。"""

import json

import numpy as np

from config import MEM_STORE


def _load():
    if MEM_STORE.exists():
        try:
            return json.loads(MEM_STORE.read_text(encoding="utf-8"))
        except Exception:
            return {"chunks": []}
    return {"chunks": []}


def _save(store):
    MEM_STORE.write_text(json.dumps(store, ensure_ascii=False), encoding="utf-8")


def clear():
    _save({"chunks": []})


def upsert(chunks):
    store = _load()
    existing = {c["id"]: c for c in store["chunks"]}
    for c in chunks:
        existing[c["id"]] = c
    store["chunks"] = list(existing.values())
    _save(store)


def all_chunks():
    return _load()["chunks"]


def vector_search(qvec, k=12):
    chunks = all_chunks()
    if not chunks:
        return []
    mat = np.array([c["embedding"] for c in chunks], dtype=float)
    q = np.array(qvec, dtype=float)
    norms = np.linalg.norm(mat, axis=1) * (np.linalg.norm(q) or 1.0)
    sims = (mat @ q) / (norms + 1e-9)
    top = sims.argsort()[::-1][:k]
    out = []
    for i in top:
        item = {k2: chunks[i][k2] for k2 in ("id", "doc", "title", "content")}
        item["score"] = float(sims[i])
        out.append(item)
    return out
