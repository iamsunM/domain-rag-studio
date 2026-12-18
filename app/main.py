from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from app.schemas import CacheBumpRequest, ChunkCompareRequest, CompareRequest, QueryRequest
from app.service import DomainRAGService
from eval.run_ablation import run_ablation_benchmark

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.rag = DomainRAGService(os.environ.get("RAG_DB", "data/rag_studio.sqlite"))
    yield
    app.state.rag.close()


app = FastAPI(
    title="Domain RAG Studio · 垂直领域知识检索与消融评测工作台",
    description="Domain-structured Chunking · Dual-Channel Hybrid Search (BM25 + Vector + RRF + Rerank) · Pre-Retrieval RBAC · Entity-Safe Two-Level Semantic Cache · Ablation Benchmark",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def workbench_ui():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>Domain RAG Studio API</h1><p>Visit <a href='/docs'>/docs</a></p>")
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/health")
def health():
    return {"status": "ok", "domains": ["medical", "industrial"], "kb_versions": app.state.rag.kb_versions}


@app.post("/api/query")
def query_rag(req: QueryRequest):
    return app.state.rag.query(
        domain=req.domain,
        query=req.query,
        role=req.role,
        strategy=req.strategy,
        top_k=req.top_k,
        use_cache=req.use_cache,
        entity_filter=req.entity_filter,
    )


@app.post("/api/compare")
def compare_strategies(req: CompareRequest):
    return app.state.rag.compare_strategies(
        domain=req.domain,
        query=req.query,
        role=req.role,
        top_k=req.top_k,
    )


@app.post("/api/chunks/compare")
def compare_chunks(req: ChunkCompareRequest):
    return app.state.rag.compare_chunking(
        domain=req.domain,
        doc_id=req.doc_id,
        fixed_chunk_size=req.fixed_chunk_size,
        fixed_overlap=req.fixed_overlap,
    )


@app.post("/api/cache/bump-version")
def bump_kb_version(req: CacheBumpRequest):
    return app.state.rag.bump_kb_version(req.domain, req.reason)


@app.get("/api/metrics")
def metrics():
    return app.state.rag.metrics()


@app.get("/api/eval/ablation")
def eval_ablation():
    return run_ablation_benchmark()
