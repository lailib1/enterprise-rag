"""测试前置：临时存储目录、关闭外部 API、强制内存向量库。"""

import os
import tempfile
from pathlib import Path

_tmp = tempfile.mkdtemp(prefix="rag-test-")
os.environ["DATA_DIR"] = _tmp
os.environ["MEM_STORE"] = os.path.join(_tmp, "store.json")
os.environ["DOCS_DIR"] = str(Path(__file__).resolve().parent / "data" / "docs")
os.environ["EMBED_API_KEY"] = ""
os.environ["CHAT_API_KEY"] = ""
os.environ["PG_DSN"] = ""
