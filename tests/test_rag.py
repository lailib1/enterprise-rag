from app import storage
from app.chunking import chunk_text
from app.rag import ask
from app.retrieval import bm25_search, retrieve
from app.seed import seed_docs


def test_chunking_ids_and_metadata():
    chunks = chunk_text("第一段内容。\n\n第二段内容。" * 5, "doc1", "测试文档", size=40)
    assert chunks
    assert chunks[0]["id"].startswith("doc1#")
    assert all(c["doc"] == "doc1" for c in chunks)


def test_seed_and_bm25_hits_correct_doc():
    seed_docs(reset=True)
    hits = bm25_search("退款多久到账", 5)
    assert hits
    assert hits[0]["doc"] == "退换货政策"


def test_hybrid_retrieve_returns_relevant_chunks():
    seed_docs(reset=True)
    chunks, mode = retrieve("快递显示签收但没收到", "hybrid", top_k=3)
    assert mode == "hybrid"
    assert chunks
    assert any(c["doc"] == "物流与配送" for c in chunks)


def test_ask_refuses_without_evidence():
    storage.clear()
    res = ask("随便问一个知识库没有的问题")
    assert res["refused"] is True
    assert "转人工" in res["answer"]
