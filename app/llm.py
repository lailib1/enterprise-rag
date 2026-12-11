"""对话模型（OpenAI 兼容）与 LLM-as-a-Judge 评分。"""

import httpx

from config import CHAT_API_KEY, CHAT_BASE_URL, CHAT_MODEL


def chat(messages, temperature=0.2, max_tokens=1024):
    if not CHAT_API_KEY:
        raise RuntimeError("CHAT_API_KEY 未配置")
    r = httpx.post(
        f"{CHAT_BASE_URL}/chat/completions",
        json={
            "model": CHAT_MODEL,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
        headers={"Authorization": f"Bearer {CHAT_API_KEY}"},
        timeout=120,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def judge_score(prompt):
    """返回 0-100 的整数评分；失败返回 None。"""
    try:
        out = chat([{"role": "user", "content": prompt}], temperature=0, max_tokens=20)
        digits = "".join(ch for ch in out if ch.isdigit())
        if not digits:
            return None
        return max(0, min(100, int(digits[:3])))
    except Exception as e:
        print(f"[judge] 评分失败: {e}")
        return None
