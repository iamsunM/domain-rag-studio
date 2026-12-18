from __future__ import annotations

import os


class GroundedAnswerGenerator:
    """
    Generates strictly grounded answers with mandatory source citations (`[doc_id · section]`).
    - Default `MODEL_MODE=offline`: deterministic grounded extraction (zero API key needed).
    - Optional `MODEL_MODE=openai`: calls OpenAI / Qwen / DeepSeek / local vLLM via OpenAI-compatible HTTP API.
    - Non-OK / low-confidence responses are ALWAYS handled deterministically to prevent hallucinations.
    """

    def __init__(self):
        self.mode = os.environ.get("MODEL_MODE", "offline")

    def synthesize(self, query: str, retrieval: dict, domain: str) -> str:
        if retrieval.get("status") != "ok" or not retrieval.get("hits"):
            domain_hint = "具体药名与症状（如阿莫西林禁忌、布洛芬用法）" if domain == "medical" else "具体机台型号或告警码（如 WB-ERR-4021、SECS-T3-TIMEOUT）"
            return (
                f"⚠️ 知识库置信度不足（score={retrieval.get('confidence', 0)}，已拦截潜在幻觉并触发安全拒答）。\n"
                f"若涉及受限专家/机密文档请切换对应 RBAC 角色；否则请补充{domain_hint}以便精准溯源。"
            )

        hits = retrieval["hits"]
        if self.mode == "openai" and os.environ.get("OPENAI_API_KEY") and os.environ.get("OPENAI_MODEL"):
            try:
                return self._call_live_llm(query, hits)
            except Exception:
                pass  # Fall back cleanly to deterministic grounded answer

        top = hits[0]
        body_lines = [line for line in top["full_text"].splitlines()[1:] if line.strip()]
        core_answer = "\n".join(body_lines)
        citations = "\n".join(
            f"- `[{h['doc_id']}]` {h['title']} · **{h['section']}** (rerank={h['scores']['rerank']}, v={h['kb_version']})"
            for h in hits[:2]
        )
        return f"{core_answer}\n\n**原文溯源引用**：\n{citations}"

    def _call_live_llm(self, query: str, hits: list[dict]) -> str:
        import httpx

        base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        model = os.environ["OPENAI_MODEL"]
        api_key = os.environ["OPENAI_API_KEY"]
        context = "\n\n".join(f"[{h['doc_id']} | {h['section']}]\n{h['full_text']}" for h in hits[:3])
        payload = {
            "model": model,
            "temperature": 0,
            "messages": [
                {
                    "role": "system",
                    "content": "你是严谨的企业垂直领域知识助手。只能严格依据提供的参考文档作答，并在句末标注 [doc_id · section] 引用出处；严禁编造文档中不存在的剂量、参数或排查步骤。",
                },
                {"role": "user", "content": f"问题：{query}\n\n参考文档：\n{context}"},
            ],
        }
        resp = httpx.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=25.0,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
