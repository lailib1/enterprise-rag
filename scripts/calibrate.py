"""校准拒答阈值：打印真实问题的重排分数分布。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.retrieval import rerank, retrieve
from app.seed import seed_docs

QUESTIONS = [
    "退款多久能到账？",
    "快递显示签收但我没收到包裹怎么办？",
    "发票抬头填错了可以重新开吗？",
    "登录时收不到短信验证码怎么办？",
    "我想咨询火星移民的办理流程。",
    "公司年会抽奖规则是什么？",
]

if __name__ == "__main__":
    seed_docs(reset=True)
    for q in QUESTIONS:
        chunks, mode = retrieve(q, "hybrid", top_k=3)
        scores = [round(c.get("rerank_score", 0), 4) for c in chunks]
        docs = [c["doc"] for c in chunks]
        print(f"{q} -> {list(zip(docs, scores))}")
