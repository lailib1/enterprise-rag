"""RAG 主流程：检索 → 阈值判断（拒答）→ 带引用的答复。"""

from config import RERANK_MIN_SCORE
from app.llm import chat
from app.retrieval import retrieve


def ask(question, mode="hybrid"):
    chunks, used_mode = retrieve(question, mode)
    if not chunks:
        return {
            "answer": "知识库中没有找到相关依据，建议转人工处理。",
            "sources": [],
            "refused": True,
            "mode": used_mode,
        }

    top_score = chunks[0].get("rerank_score", chunks[0].get("score", 0.0))
    if used_mode == "hybrid" and top_score < RERANK_MIN_SCORE:
        return {
            "answer": "知识库中没有找到足够可信的依据，建议转人工确认。",
            "sources": [],
            "refused": True,
            "mode": used_mode,
        }

    context = "\n\n".join(
        f"[{c.get('title') or c['doc']}] {c['content']}" for c in chunks
    )
    prompt = (
        "你是企业知识库问答助手。只能依据下面的资料回答，并标注引用来源（[标题]）。"
        "资料不足以回答时，必须明确说明“知识库中没有相关依据，建议转人工”，不得编造。\n\n"
        f"资料：\n{context}\n\n问题：{question}"
    )
    answer = chat([{"role": "user", "content": prompt}])
    sources = [
        {
            "doc": c["doc"],
            "title": c.get("title", ""),
            "snippet": c["content"][:120],
            "content": c["content"],
            "score": round(float(c.get("rerank_score", c.get("score", 0.0))), 4),
        }
        for c in chunks
    ]
    return {"answer": answer, "sources": sources, "refused": False, "mode": used_mode}
