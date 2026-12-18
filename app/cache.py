from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter, OrderedDict
from datetime import datetime, timezone


def _char_vec(text: str) -> dict[str, float]:
    cleaned = re.sub(r"\s+", "", text.lower())
    grams = [cleaned[i : i + n] for n in (2, 3) for i in range(max(0, len(cleaned) - n + 1))]
    if not grams:
        grams = list(cleaned)
    counts = Counter(grams)
    norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
    return {k: v / norm for k, v in counts.items()}


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())


def extract_critical_entities(query: str, known_entities: list[str]) -> set[str]:
    """
    Extract exact alarm codes (e.g., WB-ERR-4021) or known drug/machine entities.
    CRITICAL FOR SEMANTIC CACHE SAFETY:
    Prevents "阿莫西林怎么吃" from wrongly hitting cached "布洛芬怎么吃",
    or "WB-ERR-4021怎么查" from wrongly hitting cached "WB-ERR-5012怎么查"!
    """
    found: set[str] = set()
    q_upper = query.upper()
    for code in re.findall(r"[A-Z]{2,6}-[A-Z0-9]{2,6}(?:-[A-Z0-9]{2,6})?", q_upper):
        found.add(code)
    for ent in known_entities:
        # Match both full entity and core stem (e.g., "阿莫西林" for "阿莫西林胶囊")
        stem = re.sub(r"(胶囊|缓释胶囊|肠溶胶囊|缓释片|分散片|片)$", "", ent)
        if ent.lower() in query.lower() or (len(stem) >= 3 and stem.lower() in query.lower()):
            found.add(ent.upper())
    return found


class TwoLevelSemanticCache:
    """
    Two-level RAG answer cache mirroring production Caffeine (L1) + Redis (L2):
    - L1: In-process LRU dictionary for sub-millisecond hot hits
    - L2: SQLite persistent cache (mirrors Redis) supporting semantic similarity lookup
    - Safety Guard 1 (Entity Consistency): Exact entity/code sets MUST match before semantic hit is allowed
    - Safety Guard 2 (RBAC Isolation): Cache keys are strictly partitioned by `(domain, role, kb_version)`
    - Safety Guard 3 (Versioned Invalidation): Bumping `kb_version` instantly invalidates stale entries
    """

    def __init__(self, conn: sqlite3.Connection, l1_capacity: int = 128, semantic_threshold: float = 0.86):
        self.conn = conn
        self.l1_capacity = l1_capacity
        self.semantic_threshold = semantic_threshold
        self._l1: OrderedDict[str, dict] = OrderedDict()
        self.stats = {"l1_hits": 0, "l2_exact_hits": 0, "l2_semantic_hits": 0, "misses": 0, "entity_guard_blocks": 0}
        self._init_table()

    def _init_table(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS rag_semantic_cache (
                cache_key TEXT PRIMARY KEY,
                domain TEXT NOT NULL,
                role TEXT NOT NULL,
                kb_version TEXT NOT NULL,
                strategy TEXT NOT NULL,
                query TEXT NOT NULL,
                entities_json TEXT NOT NULL,
                vector_json TEXT NOT NULL,
                response_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    def _make_key(self, domain: str, role: str, kb_version: str, strategy: str, query: str) -> str:
        norm_q = re.sub(r"\s+", "", query.strip().lower())
        return f"{domain}:{role}:{kb_version}:{strategy}:{norm_q}"

    def _put_l1(self, key: str, value: dict) -> None:
        self._l1[key] = value
        self._l1.move_to_end(key)
        if len(self._l1) > self.l1_capacity:
            self._l1.popitem(last=False)

    def get(
        self,
        domain: str,
        role: str,
        kb_version: str,
        strategy: str,
        query: str,
        known_entities: list[str],
    ) -> tuple[dict | None, str]:
        exact_key = self._make_key(domain, role, kb_version, strategy, query)
        if exact_key in self._l1:
            self._l1.move_to_end(exact_key)
            self.stats["l1_hits"] += 1
            return self._l1[exact_key], "L1_EXACT"

        row = self.conn.execute(
            "SELECT response_json FROM rag_semantic_cache WHERE cache_key = ?",
            (exact_key,),
        ).fetchone()
        if row:
            val = json.loads(row[0])
            self._put_l1(exact_key, val)
            self.stats["l2_exact_hits"] += 1
            return val, "L2_EXACT"

        # Semantic similarity scan partitioned strictly by (domain, role, kb_version, strategy)
        q_entities = extract_critical_entities(query, known_entities)
        q_vec = _char_vec(query)
        rows = self.conn.execute(
            """
            SELECT query, entities_json, vector_json, response_json
            FROM rag_semantic_cache
            WHERE domain = ? AND role = ? AND kb_version = ? AND strategy = ?
            """,
            (domain, role, kb_version, strategy),
        ).fetchall()

        best_sim = 0.0
        best_val = None
        for _, ent_json, vec_json, resp_json in rows:
            cached_entities = set(json.loads(ent_json))
            sim = _cosine(q_vec, json.loads(vec_json))
            if sim >= self.semantic_threshold:
                if cached_entities != q_entities:
                    self.stats["entity_guard_blocks"] += 1
                    continue
                if sim > best_sim:
                    best_sim = sim
                    best_val = json.loads(resp_json)

        if best_val is not None:
            self._put_l1(exact_key, best_val)
            self.stats["l2_semantic_hits"] += 1
            return best_val, f"L2_SEMANTIC({round(best_sim, 3)})"

        self.stats["misses"] += 1
        return None, "MISS"

    def put(
        self,
        domain: str,
        role: str,
        kb_version: str,
        strategy: str,
        query: str,
        response: dict,
        known_entities: list[str],
    ) -> None:
        key = self._make_key(domain, role, kb_version, strategy, query)
        entities = sorted(extract_critical_entities(query, known_entities))
        vec = _char_vec(query)
        now = datetime.now(timezone.utc).isoformat()
        self._put_l1(key, response)
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO rag_semantic_cache
                (cache_key, domain, role, kb_version, strategy, query, entities_json, vector_json, response_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key,
                    domain,
                    role,
                    kb_version,
                    strategy,
                    query,
                    json.dumps(entities, ensure_ascii=False),
                    json.dumps(vec),
                    json.dumps(response, ensure_ascii=False),
                    now,
                ),
            )

    def clear_l1(self) -> None:
        self._l1.clear()

    def snapshot(self) -> dict:
        total = self.stats["l1_hits"] + self.stats["l2_exact_hits"] + self.stats["l2_semantic_hits"] + self.stats["misses"]
        hits = total - self.stats["misses"]
        return {
            **self.stats,
            "l1_size": len(self._l1),
            "hit_rate_pct": round(hits / total * 100.0, 1) if total else 0.0,
        }
