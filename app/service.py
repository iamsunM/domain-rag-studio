from __future__ import annotations

import sqlite3
import threading
import time
from collections import deque
from pathlib import Path

from app.cache import TwoLevelSemanticCache
from app.chunker import domain_structured_chunk_document, fixed_size_chunk_document
from app.corpus import ALL_CORPORA, INITIAL_KB_VERSIONS
from app.generator import GroundedAnswerGenerator
from app.retriever import DomainHybridRetriever


class DomainRAGService:
    """
    Production-pattern Vertical Domain RAG Service:
    - Dual curated domains (`medical` drug manuals + `industrial` semiconductor equipment manuals)
    - Structured chunking index + live comparison against naive fixed-size chunking
    - 4-strategy retrieval engine (`bm25_only`, `vector_only`, `hybrid_rrf`, `hybrid_rrf_rerank`)
    - Pre-retrieval RBAC ACL filtering (`standard` vs `expert`)
    - Two-level entity-safe semantic cache with KB version invalidation
    """

    def __init__(self, db_path: str = "data/rag_studio.sqlite"):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.lock = threading.RLock()

        self.kb_versions: dict[str, str] = dict(INITIAL_KB_VERSIONS)
        self.version_counters: dict[str, int] = {"medical": 1, "industrial": 1}
        self.cache = TwoLevelSemanticCache(self.conn)
        self.generator = GroundedAnswerGenerator()
        self.retrievers: dict[str, DomainHybridRetriever] = {}
        self.entities_by_domain: dict[str, list[str]] = {}
        self.recent_queries: deque[dict] = deque(maxlen=50)
        self._rebuild_all_indexes()

    def _rebuild_all_indexes(self) -> None:
        for domain, docs in ALL_CORPORA.items():
            ver = self.kb_versions[domain]
            chunks = []
            for doc in docs:
                chunks.extend(domain_structured_chunk_document(doc, kb_version=ver))
            self.retrievers[domain] = DomainHybridRetriever(chunks)
            self.entities_by_domain[domain] = [d["entity_code"] for d in docs]

    def query(
        self,
        domain: str,
        query: str,
        role: str = "standard",
        strategy: str = "hybrid_rrf_rerank",
        top_k: int = 3,
        use_cache: bool = True,
        entity_filter: str | None = None,
    ) -> dict:
        t0 = time.perf_counter()
        with self.lock:
            kb_version = self.kb_versions[domain]
            known_entities = self.entities_by_domain[domain]

            if use_cache and not entity_filter:
                cached, cache_status = self.cache.get(domain, role, kb_version, strategy, query, known_entities)
                if cached is not None:
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    out = {**cached, "cache_status": cache_status, "latency_ms": latency_ms}
                    self.recent_queries.append({
                        "domain": domain,
                        "role": role,
                        "query": query,
                        "strategy": strategy,
                        "cache_status": cache_status,
                        "status": out["status"],
                        "confidence": out["confidence"],
                        "latency_ms": latency_ms,
                    })
                    return out

            retrieval = self.retrievers[domain].retrieve(
                query=query,
                role=role,
                strategy=strategy,
                top_k=top_k,
                entity_filter=entity_filter,
            )
            answer = self.generator.synthesize(query, retrieval, domain)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            result = {
                "domain": domain,
                "role": role,
                "kb_version": kb_version,
                "strategy": strategy,
                "status": retrieval["status"],
                "confidence": retrieval["confidence"],
                "blocked_by_rbac_chunks": retrieval["blocked_by_rbac_chunks"],
                "answer": answer,
                "hits": retrieval["hits"],
                "cache_status": "MISS" if use_cache else "BYPASSED",
                "latency_ms": latency_ms,
            }
            if use_cache and not entity_filter:
                self.cache.put(domain, role, kb_version, strategy, query, result, known_entities)

            self.recent_queries.append({
                "domain": domain,
                "role": role,
                "query": query,
                "strategy": strategy,
                "cache_status": result["cache_status"],
                "status": result["status"],
                "confidence": result["confidence"],
                "latency_ms": latency_ms,
            })
            return result

    def compare_strategies(self, domain: str, query: str, role: str = "standard", top_k: int = 3) -> dict:
        """Side-by-side live A/B comparison across all 4 retrieval strategies."""
        strategies = ["bm25_only", "vector_only", "hybrid_rrf", "hybrid_rrf_rerank"]
        results: dict[str, dict] = {}
        with self.lock:
            retriever = self.retrievers[domain]
            for st in strategies:
                t0 = time.perf_counter()
                res = retriever.retrieve(query=query, role=role, strategy=st, top_k=top_k)
                res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                results[st] = res
        return {
            "domain": domain,
            "role": role,
            "kb_version": self.kb_versions[domain],
            "query": query,
            "comparisons": results,
        }

    def compare_chunking(self, domain: str, doc_id: str | None = None, fixed_chunk_size: int = 160, fixed_overlap: int = 25) -> dict:
        docs = ALL_CORPORA[domain]
        target = next((d for d in docs if d["doc_id"] == doc_id), docs[0])
        ver = self.kb_versions[domain]
        fixed = [c.to_dict() for c in fixed_size_chunk_document(target, ver, fixed_chunk_size, fixed_overlap)]
        structured = [c.to_dict() for c in domain_structured_chunk_document(target, ver)]
        return {
            "domain": domain,
            "doc_id": target["doc_id"],
            "title": target["title"],
            "available_docs": [{"doc_id": d["doc_id"], "title": d["title"], "allowed_roles": d["allowed_roles"]} for d in docs],
            "fixed_summary": {
                "chunk_count": len(fixed),
                "broken_tables": sum(1 for c in fixed if c["broken_table"]),
            },
            "structured_summary": {
                "chunk_count": len(structured),
                "broken_tables": sum(1 for c in structured if c["broken_table"]),
            },
            "fixed_chunks": fixed,
            "structured_chunks": structured,
        }

    def bump_kb_version(self, domain: str, reason: str = "") -> dict:
        """Increment KB version to atomically invalidate stale semantic cache entries."""
        with self.lock:
            self.version_counters[domain] += 1
            prefix = "med-kb-v2" if domain == "medical" else "ind-kb-v1"
            new_ver = f"{prefix}.{self.version_counters[domain]}"
            old_ver = self.kb_versions[domain]
            self.kb_versions[domain] = new_ver
            self.cache.clear_l1()
            self._rebuild_all_indexes()
            return {
                "domain": domain,
                "old_version": old_ver,
                "new_version": new_ver,
                "reason": reason,
                "cache_stats": self.cache.snapshot(),
            }

    def metrics(self) -> dict:
        with self.lock:
            return {
                "kb_versions": dict(self.kb_versions),
                "corpus_stats": {
                    dom: {
                        "documents": len(ALL_CORPORA[dom]),
                        "structured_chunks": len(self.retrievers[dom].chunks),
                    }
                    for dom in ALL_CORPORA
                },
                "cache": self.cache.snapshot(),
                "recent_queries": list(self.recent_queries)[::-1][:10],
            }

    def close(self) -> None:
        self.conn.close()
