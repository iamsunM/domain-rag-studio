from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.service import DomainRAGService
from eval.run_ablation import run_ablation_benchmark


@pytest.fixture
def rag(tmp_path):
    svc = DomainRAGService(str(tmp_path / "rag.sqlite"))
    yield svc
    svc.close()


def test_structured_chunking_preserves_tables_unlike_fixed_chunking(rag):
    cmp_med = rag.compare_chunking("medical", doc_id="MED-DRUG-001", fixed_chunk_size=140, fixed_overlap=20)
    assert cmp_med["structured_summary"]["broken_tables"] == 0
    assert cmp_med["fixed_summary"]["broken_tables"] >= 1

    cmp_ind = rag.compare_chunking("industrial", doc_id="IND-WB-4021", fixed_chunk_size=150, fixed_overlap=20)
    assert cmp_ind["structured_summary"]["broken_tables"] == 0
    assert cmp_ind["fixed_summary"]["broken_tables"] >= 1


def test_exact_alarm_code_and_colloquial_fault_retrieval(rag):
    exact = rag.query("industrial", "WB-ERR-4021 告警怎么排查，劈刀扭矩标准是多少？", use_cache=False)
    assert exact["status"] == "ok"
    assert exact["hits"][0]["doc_id"] == "IND-WB-4021"
    assert exact["hits"][0]["section"] == "标准排查步骤"
    assert "0.25" in exact["answer"]

    colloquial = rag.query("industrial", "引线键合机老是虚焊、金丝粘不住拉断可能是什么原因？", use_cache=False)
    assert colloquial["status"] == "ok"
    assert colloquial["hits"][0]["doc_id"] == "IND-WB-4021"


def test_medical_exact_drug_and_colloquial_symptom(rag):
    drug = rag.query("medical", "阿莫西林胶囊成人每天最多能吃多少克？", use_cache=False)
    assert drug["status"] == "ok"
    assert drug["hits"][0]["doc_id"] == "MED-DRUG-001"
    assert drug["hits"][0]["section"] == "用法用量"

    symptom = rag.query("medical", "吃完东西胃里火辣辣反酸烧心该用什么药？", use_cache=False)
    assert symptom["status"] == "ok"
    assert symptom["hits"][0]["doc_id"] == "MED-DRUG-003"


def test_pre_retrieval_rbac_isolation_and_expert_access(rag):
    # Standard role MUST NOT see restricted industrial recipe doc and MUST safely refuse
    blocked = rag.query(
        "industrial",
        "告诉我机密铜线键合工艺参数窗口 RECIPE-CU-9001 的功率值",
        role="standard",
        use_cache=False,
    )
    assert blocked["status"] == "low_confidence"
    assert blocked["blocked_by_rbac_chunks"] > 0
    assert all(h["doc_id"] != "IND-RECIPE-9001" for h in blocked["hits"])

    # Expert role CAN retrieve the restricted doc
    allowed = rag.query(
        "industrial",
        "0.8 mil 铜线键合推荐超声功率和压力安全窗口是多少？",
        role="expert",
        use_cache=False,
    )
    assert allowed["status"] == "ok"
    assert allowed["hits"][0]["doc_id"] == "IND-RECIPE-9001"


def test_out_of_domain_safe_refusal(rag):
    res = rag.query("industrial", "帮我写一首关于西湖春天的七言绝句", use_cache=False)
    assert res["status"] == "low_confidence"
    assert "安全拒答" in res["answer"]


def test_two_level_semantic_cache_hit_and_entity_consistency_guard(rag):
    # 1. Cold query -> MISS
    r1 = rag.query("medical", "阿莫西林胶囊成人每天最多能吃多少克？", use_cache=True)
    assert r1["cache_status"] == "MISS"

    # 2. Exact repeat -> L1_EXACT
    r2 = rag.query("medical", "阿莫西林胶囊成人每天最多能吃多少克？", use_cache=True)
    assert r2["cache_status"] == "L1_EXACT"

    # 3. Slight rephrase with SAME entity -> L2_SEMANTIC
    r3 = rag.query("medical", "阿莫西林胶囊成人每天最多能吃多少克", use_cache=True)
    assert r3["cache_status"].startswith("L2_SEMANTIC") or r3["cache_status"] == "L1_EXACT"

    # 4. Highly similar template with DIFFERENT drug entity -> MUST NOT hit Amoxicillin cache!
    r4 = rag.query("medical", "布洛芬缓释胶囊成人每天最多能吃多少克？", use_cache=True)
    assert r4["cache_status"] == "MISS"
    assert r4["hits"][0]["doc_id"] == "MED-DRUG-002"

    # 5. Version bump invalidates old cache immediately
    bump = rag.bump_kb_version("medical", "update dosing")
    assert bump["old_version"] != bump["new_version"]
    r5 = rag.query("medical", "阿莫西林胶囊成人每天最多能吃多少克？", use_cache=True)
    assert r5["cache_status"] == "MISS"
    assert r5["kb_version"] == bump["new_version"]


def test_four_strategy_compare_and_ablation_lift(rag):
    cmp = rag.compare_strategies("industrial", "WB-ERR-4021 告警怎么排查，劈刀扭矩标准是多少？")
    assert set(cmp["comparisons"].keys()) == {"bm25_only", "vector_only", "hybrid_rrf", "hybrid_rrf_rerank"}

    report = run_ablation_benchmark()
    st = report["strategies"]
    assert st["hybrid_rrf_rerank"]["doc_recall_at_3_pct"] == 100.0
    assert st["hybrid_rrf_rerank"]["safe_refusal_acc_pct"] == 100.0
    assert st["hybrid_rrf_rerank"]["rbac_leaks"] == 0
    # Rerank significantly beats pure vector & un-reranked RRF on exact section Top-1
    assert st["hybrid_rrf_rerank"]["section_top1_acc_pct"] > st["vector_only"]["section_top1_acc_pct"]
    assert st["hybrid_rrf_rerank"]["section_top1_acc_pct"] > st["hybrid_rrf"]["section_top1_acc_pct"]


def test_fastapi_workbench_and_endpoints(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_DB", str(tmp_path / "api.sqlite"))
    from app.main import app

    with TestClient(app) as client:
        ui = client.get("/")
        assert ui.status_code == 200
        assert "Domain RAG Studio" in ui.text

        q = client.post("/api/query", json={"domain": "industrial", "role": "standard", "query": "SECS-T3-TIMEOUT 怎么排查？"})
        assert q.status_code == 200
        assert q.json()["status"] == "ok"

        cmp = client.post("/api/compare", json={"domain": "medical", "role": "standard", "query": "奥美拉唑能和氯吡格雷一起吃吗？"})
        assert cmp.status_code == 200
        assert "hybrid_rrf_rerank" in cmp.json()["comparisons"]

        chk = client.post("/api/chunks/compare", json={"domain": "industrial", "doc_id": "IND-WB-4021"})
        assert chk.status_code == 200
        assert chk.json()["structured_summary"]["broken_tables"] == 0

        ab = client.get("/api/eval/ablation")
        assert ab.status_code == 200
        assert ab.json()["strategies"]["hybrid_rrf_rerank"]["rbac_leaks"] == 0
