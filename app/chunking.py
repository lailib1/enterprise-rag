"""文本切分：按标题与段落切块，带重叠，保留文档/章节元信息。"""

import re

from config import CHUNK_OVERLAP, CHUNK_SIZE


def split_paragraphs(text):
    text = re.sub(r"\r\n", "\n", text)
    parts = re.split(r"\n\s*\n", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_text(text, doc, title="", size=None, overlap=None):
    size = size or CHUNK_SIZE
    overlap = overlap or CHUNK_OVERLAP
    chunks = []
    current = ""
    for para in split_paragraphs(text):
        if len(current) + len(para) + 2 <= size:
            current = (current + "\n\n" + para).strip()
        else:
            if current:
                chunks.append(current)
            # 段落本身超长时按固定窗口切
            if len(para) > size:
                start = 0
                while start < len(para):
                    chunks.append(para[start:start + size])
                    start += size - overlap
                current = ""
            else:
                current = para
    if current:
        chunks.append(current)

    out = []
    for i, c in enumerate(chunks):
        out.append({
            "id": f"{doc}#{i}",
            "doc": doc,
            "title": title,
            "content": c,
        })
    return out
