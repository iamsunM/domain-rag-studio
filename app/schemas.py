from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field

DomainType = Literal["medical", "industrial"]
RoleType = Literal["standard", "expert"]
StrategyType = Literal["bm25_only", "vector_only", "hybrid_rrf", "hybrid_rrf_rerank"]


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    domain: DomainType = "industrial"
    role: RoleType = "standard"
    query: str = Field(min_length=2, max_length=500)
    strategy: StrategyType = "hybrid_rrf_rerank"
    top_k: int = Field(default=3, ge=1, le=10)
    use_cache: bool = True
    entity_filter: str | None = None


class CompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    domain: DomainType = "industrial"
    role: RoleType = "standard"
    query: str = Field(min_length=2, max_length=500)
    top_k: int = Field(default=3, ge=1, le=5)


class ChunkCompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    domain: DomainType = "medical"
    doc_id: str | None = None
    fixed_chunk_size: int = Field(default=160, ge=80, le=500)
    fixed_overlap: int = Field(default=25, ge=0, le=100)


class CacheBumpRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    domain: DomainType = "industrial"
    reason: str = Field(default="知识库文档热更新，递增版本号使旧缓存失效", max_length=200)
