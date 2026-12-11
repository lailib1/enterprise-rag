# 企业知识库 RAG（pgvector 混合检索 + LLM-as-a-Judge 评测）

面向企业 FAQ / 内部知识库的检索增强问答服务：文档切块入库，**BM25 + 向量双路召回 → RRF 融合 → 重排**，
答复强制引用来源、无依据自动拒答；自带两套检索模式的对比评测（检索指标 + LLM 评分）。

## 架构

```mermaid
flowchart LR
    Q[用户问题] --> R[检索层]
    R --> B[BM25 召回]
    R --> V[向量召回<br/>bge-m3 + pgvector]
    B & V --> F[RRF 融合]
    F --> RR[重排<br/>bge-reranker]
    RR --> G[答案生成<br/>引用来源 / 阈值拒答]
    G --> A[答案 + Sources]
    D[Markdown 文档] --> C[切块] --> E[Embedding] --> P[(pgvector)]
    P --> V
```

## 特性

- 文档切块（按段落 + 重叠窗口），保留文档/标题元信息
- Embedding：硅基流动 `BAAI/bge-m3`（1024 维），无 Key 时自动降级哈希向量（离线演示）
- 向量库：pgvector（PostgreSQL 16）；未配置 `PG_DSN` 时使用内存向量库（JSON 持久化）
- 混合检索：BM25（jieba）与向量检索各取 Top-K，RRF 融合后重排
- 阈值拒答：重排分数低于阈值返回“建议转人工”，不编造
- 评测：11 条评测集，BM25 基线 vs 混合检索对比；LLM-as-a-Judge 评分（忠实度/相关性）

## 快速开始（内存模式，无需数据库）

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
cp .env.example .env   # 填入 EMBED/CHAT API Key（硅基流动）
python -m app.seed     # 入库
uvicorn app.main:app --port 8001
```

## pgvector 模式

```bash
docker compose up -d --build   # app: http://127.0.0.1:8001
```

国内无法拉取镜像时，先将基础镜像从镜像站拉取并打 tag（见项目 1 的相同做法）。

## 评测

```bash
python evals/run_eval.py       # 输出 evals/report.md 与 report.json
```

## API

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/ingest` | 重新入库 `data/docs/*.md` |
| POST | `/api/ask` | `{question, mode: hybrid\|bm25}` |
| GET | `/api/health` | 健康检查 |
| GET | `/api/stats` | 分块与文档统计 |

## 技术栈

Python · FastAPI · pgvector · jieba/BM25 · RRF · bge-m3/bge-reranker · Docker
