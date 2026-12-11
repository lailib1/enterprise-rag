"""Embedding：优先调用 OpenAI 兼容 /embeddings；无 Key 或失败时降级为哈希向量（离线演示用）。"""

import hashlib
import math

import httpx
import jieba

from config import EMBED_API_KEY, EMBED_BASE_URL, EMBED_DIM, EMBED_MODEL


def _hash_embed(text, dim=None):
    dim = dim or EMBED_DIM
    vec = [0.0] * dim
    for word in jieba.cut(text):
        word = word.strip()
        if not word:
            continue
        h = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16)
        vec[h % dim] += 1.0 if (h >> 8) % 2 == 0 else -1.0
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def embed_texts(texts):
    if EMBED_API_KEY:
        try:
            r = httpx.post(
                f"{EMBED_BASE_URL}/embeddings",
                json={"model": EMBED_MODEL, "input": texts},
                headers={"Authorization": f"Bearer {EMBED_API_KEY}"},
                timeout=90,
            )
            r.raise_for_status()
            return [d["embedding"] for d in r.json()["data"]]
        except Exception as e:  # 降级：离线可用性优先
            print(f"[embeddings] API 失败，使用哈希向量降级: {e}")
    return [_hash_embed(t) for t in texts]
