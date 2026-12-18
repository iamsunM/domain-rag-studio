from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from app.chunker import Chunk


# Compact semantic concept clusters simulating domain-tuned Embedding alignment
# (maps colloquial user phrasings onto canonical medical/industrial concepts so Vector search shines on colloquial queries
# while BM25 shines on exact alarm codes & drug names).
CONCEPT_GROUPS: list[tuple[str, list[str]]] = [
    ("concept_acid_reflux", ["反酸", "烧心", "胃酸", "胃灼热", "火辣辣", "食管炎", "胃溃疡", "奥美拉唑", "质子泵"]),
    ("concept_fever_pain", ["发烧", "发热", "退烧", "头痛", "牙痛", "止痛", "镇痛", "痛经", "布洛芬", "非甾体"]),
    ("concept_penicillin", ["青霉素", "扁桃体", "中耳炎", "上呼吸道", "链球菌", "阿莫西林", "皮试", "抗生素"]),
    ("concept_diabetes", ["血糖", "降糖", "控糖", "糖尿病", "造影剂", "乳酸酸中毒", "二甲双胍"]),
    ("concept_allergy", ["过敏", "鼻炎", "打喷嚏", "流涕", "荨麻疹", "皮肤痒", "不犯困", "嗜睡", "氯雷他定"]),
    ("concept_cephalosporin", ["头孢", "双硫仑", "喝酒", "饮酒", "肺炎", "头孢克肟"]),
    ("concept_drug_interaction", ["联合用药", "相互作用", "高危处方", "拦截", "氯吡格雷", "华法林"]),
    ("concept_wire_bond_nsop", ["虚焊", "粘不住", "焊不住", "断丝", "拉断", "焊球", "劈刀", "超声", "变幅杆", "阻抗", "nsop"]),
    ("concept_xy_servo", ["卡顿", "异响", "定位不准", "偏差", "导轨", "光栅尺", "伺服", "拖链", "跟随误差", "xy"]),
    ("concept_secs_gem", ["断连", "通讯超时", "通信异常", "上不去", "收不到回复", "s6f11", "s1f13", "hsms", "mes", "secs", "gem", "eap"]),
    ("concept_vision_pr", ["拍不清", "识别失败", "对位不准", "反光", "光源", "镜头", "相机", "模板匹配", "视觉", "pattern"]),
    ("concept_heater_temp", ["温度不稳", "温漂", "加热", "热电偶", "温控", "pid", "氮气", "保护气", "workholder"]),
    ("concept_cu_recipe", ["铜线", "工艺窗口", "键合压力", "超声功率", "拉力测试", "首件", "recipe", "机密"]),
]

SECTION_INTENT_HINTS: list[tuple[list[str], list[str]]] = [
    (["禁忌", "不能吃", "禁用", "喝酒", "饮酒", "孕妇", "过敏", "停药"], ["禁忌症", "不良反应与警示"]),
    (["怎么吃", "剂量", "一天几次", "几粒", "上限", "最多", "多少克", "多少粒", "每天", "拆开", "空腹", "餐前", "餐后", "用法"], ["用法用量"]),
    (["治什么", "用于", "适应症", "症状", "缓解", "什么药"], ["适应症"]),
    (["一起吃", "合用", "联用", "相互作用", "拦截"], ["药物相互作用", "高危联合用药拦截清单"]),
    (["怎么查", "怎么修", "排查", "步骤", "处理", "扭矩", "擦拭", "校准"], ["标准排查步骤"]),
    (["原因", "根因", "为什么", "现象"], ["故障现象与典型根因"]),
    (["红线", "远程", "屏蔽", "确认", "审批"], ["安全红线", "变更审批要求"]),
    (["窗口", "参数", "功率", "压力", "流量"], ["核心工艺安全窗口"]),
]


def tokenize_lexical(text: str) -> list[str]:
    text = text.lower()
    codes_and_words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)+|[a-z0-9_]+", text)
    zh_chars = re.findall(r"[\u4e00-\u9fff]", text)
    zh_bigrams = [zh_chars[i] + zh_chars[i + 1] for i in range(len(zh_chars) - 1)]
    return codes_and_words + zh_chars + zh_bigrams


def build_semantic_vector(text: str) -> dict[str, float]:
    """
    Hybrid offline semantic vector combining domain concept axes (weighted) and char-ngrams.
    Cleanly models dense embedding behavior in zero-key offline mode.
    """
    low = text.lower()
    weights: Counter = Counter()
    for cid, keywords in CONCEPT_GROUPS:
        matches = sum(1 for kw in keywords if kw in low)
        if matches > 0:
            weights[cid] += 2.6 * math.log1p(matches)

    cleaned = re.sub(r"\s+", "", low)
    for n in (2, 3):
        for i in range(max(0, len(cleaned) - n + 1)):
            weights[f"g:{cleaned[i:i+n]}"] += 0.35

    norm = math.sqrt(sum(v * v for v in weights.values())) or 1.0
    return {k: v / norm for k, v in weights.items()}


def cosine_sim(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())


@dataclass
class ScoredChunk:
    chunk: Chunk
    bm25_score: float
    vector_score: float
    rrf_score: float
    rerank_score: float
    final_score: float

    def to_dict(self, rank: int) -> dict:
        return {
            "rank": rank,
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "title": self.chunk.title,
            "entity_code": self.chunk.entity_code,
            "section": self.chunk.section,
            "kb_version": self.chunk.kb_version,
            "allowed_roles": self.chunk.allowed_roles,
            "has_table": self.chunk.has_table,
            "snippet": self.chunk.text[:220] + ("..." if len(self.chunk.text) > 220 else ""),
            "full_text": self.chunk.text,
            "scores": {
                "bm25": round(self.bm25_score, 4),
                "vector": round(self.vector_score, 4),
                "rrf": round(self.rrf_score, 4),
                "rerank": round(self.rerank_score, 4),
                "final": round(self.final_score, 4),
            },
        }


class DomainHybridRetriever:
    """
    Supports 4 retrieval strategies on the exact same chunk index for live A/B comparison & ablation:
    - `bm25_only`
    - `vector_only`
    - `hybrid_rrf` (BM25 + Vector -> RRF k=60)
    - `hybrid_rrf_rerank` (RRF Top-M -> Cross-Signal Rerank with exact-code & section-intent awareness)

    Security: Enforces PRE-RETRIEVAL RBAC ACL filtering (`role in chunk.allowed_roles`) before any scoring.
    """

    def __init__(self, chunks: list[Chunk], min_confidence: float = 0.24):
        self.chunks = chunks
        self.min_confidence = min_confidence
        self._tokens: list[list[str]] = []
        self._tf: list[Counter] = []
        self._vectors: list[dict[str, float]] = []
        self._df: Counter = Counter()
        self._avg_dl: float = 1.0
        self._build_index()

    def _build_index(self) -> None:
        total_len = 0
        for c in self.chunks:
            toks = tokenize_lexical(c.text)
            tf = Counter(toks)
            self._tokens.append(toks)
            self._tf.append(tf)
            self._vectors.append(build_semantic_vector(c.text))
            total_len += len(toks)
            for term in tf:
                self._df[term] += 1
        self._avg_dl = total_len / max(1, len(self.chunks))

    def _bm25(self, query: str, indices: list[int], k1: float = 1.5, b: float = 0.75) -> dict[int, float]:
        q_toks = tokenize_lexical(query)
        n_docs = len(self.chunks)
        scores: dict[int, float] = {}
        for idx in indices:
            dl = len(self._tokens[idx]) or 1
            tf = self._tf[idx]
            s = 0.0
            for t in q_toks:
                if t not in tf:
                    continue
                df = self._df[t]
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                freq = tf[t]
                s += idf * (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * dl / self._avg_dl))
            scores[idx] = s
        return scores

    def _vector(self, query: str, indices: list[int]) -> dict[int, float]:
        q_vec = build_semantic_vector(query)
        return {idx: cosine_sim(q_vec, self._vectors[idx]) for idx in indices}

    def _rerank(self, query: str, chunk: Chunk, bm25: float, vec: float) -> float:
        q_low = query.lower()
        # 1. Exact entity / alarm code hit bonus (crucial for drug names & WB-ERR-4021)
        entity_stem = re.sub(r"(胶囊|缓释胶囊|肠溶胶囊|缓释片|分散片|片)$", "", chunk.entity_code).lower()
        exact_entity_hit = 1.0 if (chunk.entity_code.lower() in q_low or (len(entity_stem) >= 3 and entity_stem in q_low)) else 0.0

        # 2. Section intent match bonus (e.g., asking "禁忌" boosts 禁忌症 chunk over 适应症 chunk)
        section_bonus = 0.0
        for q_hints, target_sections in SECTION_INTENT_HINTS:
            if any(h in q_low for h in q_hints) and any(ts in chunk.section for ts in target_sections):
                section_bonus = 1.0
                break

        bm25_norm = 1.0 - math.exp(-bm25 / 12.0) if bm25 > 0 else 0.0
        vec_norm = min(1.0, vec * 1.35)
        return round(0.32 * vec_norm + 0.28 * bm25_norm + 0.25 * exact_entity_hit + 0.15 * section_bonus, 4)

    def retrieve(
        self,
        query: str,
        role: str = "standard",
        strategy: str = "hybrid_rrf_rerank",
        top_k: int = 3,
        entity_filter: str | None = None,
        rrf_k: int = 60,
    ) -> dict:
        # Step 1: Strict PRE-RETRIEVAL RBAC & metadata filtering
        eligible: list[int] = []
        blocked_by_rbac = 0
        for i, c in enumerate(self.chunks):
            if role not in c.allowed_roles:
                blocked_by_rbac += 1
                continue
            if entity_filter and entity_filter.lower() not in c.entity_code.lower():
                continue
            eligible.append(i)

        if not eligible:
            return {
                "status": "low_confidence",
                "strategy": strategy,
                "confidence": 0.0,
                "blocked_by_rbac_chunks": blocked_by_rbac,
                "hits": [],
                "reason": "权限过滤后无可用知识片段",
            }

        bm25_map = self._bm25(query, eligible)
        vec_map = self._vector(query, eligible)

        bm25_ranked = sorted(eligible, key=lambda i: bm25_map[i], reverse=True)
        vec_ranked = sorted(eligible, key=lambda i: vec_map[i], reverse=True)

        rrf_map: dict[int, float] = defaultdict(float)
        for rank, idx in enumerate(bm25_ranked, start=1):
            if bm25_map[idx] > 0:
                rrf_map[idx] += 1.0 / (rrf_k + rank)
        for rank, idx in enumerate(vec_ranked, start=1):
            if vec_map[idx] > 0.08:
                rrf_map[idx] += 1.0 / (rrf_k + rank)

        # Candidate selection & ordering per strategy
        if strategy == "bm25_only":
            ordered = bm25_ranked[: max(top_k, 6)]
        elif strategy == "vector_only":
            ordered = vec_ranked[: max(top_k, 6)]
        elif strategy == "hybrid_rrf":
            ordered = sorted(eligible, key=lambda i: (rrf_map[i], bm25_map[i], vec_map[i]), reverse=True)[: max(top_k, 6)]
        else:
            # Coarse RRF top-10 -> Cross-signal Rerank
            coarse = sorted(eligible, key=lambda i: (rrf_map[i], vec_map[i], bm25_map[i]), reverse=True)[:10]
            ordered = sorted(
                coarse,
                key=lambda i: (self._rerank(query, self.chunks[i], bm25_map[i], vec_map[i]), rrf_map[i]),
                reverse=True,
            )

        scored: list[ScoredChunk] = []
        for idx in ordered[:top_k]:
            c = self.chunks[idx]
            rr = self._rerank(query, c, bm25_map[idx], vec_map[idx])
            if strategy == "bm25_only":
                final = 1.0 - math.exp(-bm25_map[idx] / 12.0) if bm25_map[idx] > 0 else 0.0
            elif strategy == "vector_only":
                final = min(1.0, vec_map[idx] * 1.35)
            elif strategy == "hybrid_rrf":
                final = min(1.0, rrf_map[idx] * 30.0)
            else:
                final = rr
            scored.append(
                ScoredChunk(
                    chunk=c,
                    bm25_score=bm25_map[idx],
                    vector_score=vec_map[idx],
                    rrf_score=rrf_map[idx],
                    rerank_score=rr,
                    final_score=final,
                )
            )

        # Unified confidence score based on top rerank quality (guarantees fair safe-refusal across all strategies)
        top_conf = scored[0].rerank_score if scored else 0.0

        # Explicit Code Mismatch Guard: if the user asked for a specific Alarm/Recipe code (e.g., RECIPE-CU-9001)
        # that does not exist in the top retrieved chunk (e.g., blocked by RBAC or unknown code), refuse safely!
        explicit_codes = re.findall(r"[A-Z]{2,6}-[A-Z0-9]{2,6}(?:-[A-Z0-9]{2,6})?", query.upper())
        if explicit_codes and scored:
            top_upper = (scored[0].chunk.entity_code + " " + scored[0].chunk.text).upper()
            if not any(code in top_upper for code in explicit_codes):
                return {
                    "status": "low_confidence",
                    "strategy": strategy,
                    "confidence": round(min(top_conf, 0.15), 4),
                    "blocked_by_rbac_chunks": blocked_by_rbac,
                    "hits": [],
                    "reason": f"未在当前权限可见知识库中命中显式编码 {explicit_codes}（可能不存在或受 RBAC 权限隔离），已触发安全拒答",
                }

        # Also verify the top hit actually has lexical or semantic overlap
        if not scored or top_conf < self.min_confidence or (scored[0].bm25_score <= 0 and scored[0].vector_score < 0.15):
            return {
                "status": "low_confidence",
                "strategy": strategy,
                "confidence": round(top_conf, 4),
                "blocked_by_rbac_chunks": blocked_by_rbac,
                "hits": [s.to_dict(rank=i + 1) for i, s in enumerate(scored) if s.rerank_score >= 0.1],
                "reason": "检索置信度低于安全阈值（或文档受 RBAC 权限隔离），触发安全拒答以防模型幻觉",
            }

        return {
            "status": "ok",
            "strategy": strategy,
            "confidence": round(top_conf, 4),
            "blocked_by_rbac_chunks": blocked_by_rbac,
            "hits": [s.to_dict(rank=i + 1) for i, s in enumerate(scored)],
        }
