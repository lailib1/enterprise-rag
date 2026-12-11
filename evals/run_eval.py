"""RAG 评测：BM25 基线 vs 混合检索+重排，检索指标 + LLM-as-a-Judge。"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.rag import ask
from app.seed import seed_docs
from app.llm import judge_score
from config import CHAT_API_KEY

DATASET = Path(__file__).resolve().parent / "dataset.json"


def retrieval_metrics(sources, relevant_docs):
    rel = set(relevant_docs)
    found = [s["doc"] for s in sources]
    if not rel:
        return {"precision": None, "recall": None, "hit1": None, "mrr": None}
    if not found:
        return {"precision": 0.0, "recall": 0.0, "hit1": 0.0, "mrr": 0.0}
    precision = sum(1 for d in found if d in rel) / len(found)
    recall = len(rel & set(found)) / len(rel)
    hit1 = 1.0 if found[0] in rel else 0.0
    mrr = 0.0
    for rank, doc in enumerate(found, 1):
        if doc in rel:
            mrr = 1.0 / rank
            break
    return {"precision": precision, "recall": recall, "hit1": hit1, "mrr": mrr}


def judge_answer(question, answer, sources):
    context = "\n".join(s.get("content") or s.get("snippet", "") for s in sources)
    faithfulness = judge_score(
        "请只输出 0-100 的整数。判断下面的「答案」中的事实是否都能在「资料」中找到依据，"
        "编造或超出资料的内容越多分数越低。\n"
        f"资料：{context}\n答案：{answer}"
    )
    relevancy = judge_score(
        "请只输出 0-100 的整数。判断「答案」是否直接、完整地回答了「问题」。\n"
        f"问题：{question}\n答案：{answer}"
    )
    return faithfulness, relevancy


def run_mode(dataset, mode, judge=True):
    rows = []
    for idx, item in enumerate(dataset, 1):
        result = ask(item["question"], mode=mode)
        m = retrieval_metrics(result["sources"], item["relevant_docs"])
        expected_refusal = not item["relevant_docs"]
        refusal_ok = (result["refused"] == expected_refusal)
        faith = relev = None
        if judge and CHAT_API_KEY and not result["refused"]:
            faith, relev = judge_answer(item["question"], result["answer"], result["sources"])
        rows.append({
            "question": item["question"],
            "refused": result["refused"],
            "refusal_ok": refusal_ok,
            **m,
            "faithfulness": faith,
            "relevancy": relev,
            "answer": result["answer"],
        })
        print(f"  [{mode}] {idx}/{len(dataset)} done", flush=True)
    return rows


def avg(values):
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 3) if vals else None


def summarize(rows):
    return {
        "n": len(rows),
        "hit1": avg([r["hit1"] for r in rows]),
        "mrr": avg([r["mrr"] for r in rows]),
        "precision": avg([r["precision"] for r in rows]),
        "recall": avg([r["recall"] for r in rows]),
        "refusal_accuracy": avg([1.0 if r["refusal_ok"] else 0.0 for r in rows]),
        "faithfulness": avg([r["faithfulness"] for r in rows]),
        "relevancy": avg([r["relevancy"] for r in rows]),
    }


def main():
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    seed_info = seed_docs(reset=True)
    print("seed:", seed_info)

    results = {}
    for mode in ("bm25", "hybrid"):
        print(f"running mode={mode} ...", flush=True)
        # LLM 评审只在主链路（hybrid）上执行，bm25 只看检索指标，控制耗时
        results[mode] = run_mode(dataset, mode, judge=(mode == "hybrid"))

    summary = {mode: summarize(rows) for mode, rows in results.items()}

    report = {
        "seed": seed_info,
        "judge_enabled": bool(CHAT_API_KEY),
        "summary": summary,
        "details": results,
    }
    out_json = Path(__file__).resolve().parent / "report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# RAG 评测报告", "", f"知识库：{seed_info['docs']} 篇文档 / {seed_info['chunks']} 个分块",
             f"评测集：{len(dataset)} 题；LLM-as-a-Judge：{'开启' if CHAT_API_KEY else '未配置 Key（仅检索指标）'}",
             "", "| 指标 | BM25 基线 | 混合检索+重排 |", "|---|---|---|"]
    for key, name in [("hit1", "Hit@1（Top1 是否命中）"), ("mrr", "MRR"),
                      ("recall", "上下文召回率"), ("precision", "上下文精确率（受 top-k 影响）"),
                      ("refusal_accuracy", "拒答准确率"), ("faithfulness", "答案忠实度(0-100)"),
                      ("relevancy", "答案相关性(0-100)")]:
        lines.append(f"| {name} | {summary['bm25'][key]} | {summary['hybrid'][key]} |")
    (Path(__file__).resolve().parent / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
