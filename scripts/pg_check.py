"""pgvector 模式验证：建表 → 入库 → 检索问答 → 拒答。"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import storage
from app.rag import ask
from app.seed import seed_docs

storage.init()
info = seed_docs(reset=True)
result = ask("退款多久能到账？")
refusal = ask("我想咨询火星移民的办理流程。")

out = {
    "seed": info,
    "answer_refused": result["refused"],
    "answer_sources": [s["doc"] for s in result["sources"]],
    "answer": result["answer"][:120],
    "refusal_refused": refusal["refused"],
}
Path("scripts/pg_check.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
)
print("saved")
