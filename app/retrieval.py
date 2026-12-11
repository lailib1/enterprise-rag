"""混合检索：BM25 + 向量召回，RRF 融合，重排（硅基流动 /rerank）。"""

import math
from collections import Counter

import httpx
import jieba

from app import storage
from app.embeddings import embed_texts


def tokenize(text):
    return [w.strip() for w in jieba.cut(text) if w.strip()]


def bm25_search(query, k=12):
    chunks = storage.all_chunks()
    if not chunks:
        return []
    docs = [tokenize((c.get("title") or "") + " " + c["content"]) for c in chunks]
    n = len(docs)
    avgdl = sum(len(d) for d in docs) / n
    df = Counter()
    for d in docs:
        for term in set(d):
            df[term] += 1
    q = tokenize(query)
    scored = []
    for i, d in enumerate(docs):
        tf = Counter(d)
        s = 0.0
        for term in q:
            if term not in tf:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            s += idf * tf[term] * 2.2 / (tf[term] + 1.2 * (0.25 + 0.75 * len(d) / avgdl))
        if s > 0:
            scored.append((s, chunks[i]))
    scored.sort(key=lambda x: -x[0])
    return [
        {"score": s, **{key: c[key] for key in ("id", "doc", "title", "content")}}
        for s, c in scored[:k]
    ]


def vector_search(query, k=12):
    qvec = embed_texts([query])[0]
    return storage.vector_search(qvec, k)


def rrf_fuse(lists, rrf_k=60):
    scores, items = {}, {}
    for lst in lists:
        for rank, item in enumerate(lst):
            key = item["id"]
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank + 1)
            items.setdefault(key, item)
    fused = [{**items[key], "rrf": round(score, 5)} for key, score in scores.items()]
    fused.sort(key=lambda x: -x["rrf"])
    return fused


def rerank(query, candidates, top_k=4):
    from config import EMBED_API_KEY, EMBED_BASE_URL, RERANK_MODEL

    if not candidates:
        return []
    if EMBED_API_KEY:
        try:
            r = httpx.post(
                f"{EMBED_BASE_URL}/rerank",
                json={
                    "model": RERANK_MODEL,
                    "query": query,
                    "documents": [c["content"] for c in candidates],
                    "top_n": top_k,
                },
                headers={"Authorization": f"Bearer {EMBED_API_KEY}"},
                timeout=60,
            )
            r.raise_for_status()
            results = r.json().get("results", [])
            out = []
            for item in results[:top_k]:
                c = dict(candidates[item["index"]])
                c["rerank_score"] = float(item.get("relevance_score", 0.0))
                out.append(c)
            if out:
                return out
        except Exception as e:
            print(f"[rerank] API 失败，使用融合排序降级: {e}")
    return candidates[:top_k]


def retrieve(query, mode="hybrid", k=12, top_k=4):
    if mode == "bm25":
        return bm25_search(query, k)[:top_k], "bm25"
    vec = vector_search(query, k)
    bm = bm25_search(query, k)
    fused = rrf_fuse([vec, bm])
    return rerank(query, fused[:20], top_k), "hybrid"
