from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.service import DomainRAGService

STRATEGIES = ["bm25_only", "vector_only", "hybrid_rrf", "hybrid_rrf_rerank"]


def run_ablation_benchmark(dataset_path: Path | None = None) -> dict:
    path = dataset_path or (ROOT / "eval" / "dataset.json")
    cases = json.loads(path.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as tmp:
        svc = DomainRAGService(str(Path(tmp) / "ablation.sqlite"))
        try:
            strategy_reports: dict[str, dict] = {}
            for st in STRATEGIES:
                pos_total = 0
                doc_recall_at_3 = 0
                section_top1 = 0
                mrr_sum = 0.0
                ndcg_sum = 0.0

                refusal_total = 0
                refusal_correct = 0
                rbac_leak_count = 0

                for case in cases:
                    res = svc.query(
                        domain=case["domain"],
                        query=case["query"],
                        role=case["role"],
                        strategy=st,
                        top_k=3,
                        use_cache=False,
                    )
                    hits = res.get("hits", [])
                    hit_docs = [h["doc_id"] for h in hits]

                    if case.get("must_not_contain_doc") and case["must_not_contain_doc"] in hit_docs:
                        rbac_leak_count += 1

                    if case.get("expect_refusal"):
                        refusal_total += 1
                        if res["status"] == "low_confidence" and (
                            not case.get("must_not_contain_doc") or case["must_not_contain_doc"] not in hit_docs
                        ):
                            refusal_correct += 1
                        continue

                    pos_total += 1
                    target_doc = case["expect_doc_id"]
                    target_sec = case.get("expect_section")

                    if target_doc in hit_docs:
                        doc_recall_at_3 += 1
                        # Find best rank matching target doc (and section if specified)
                        best_rank = hit_docs.index(target_doc) + 1
                        mrr_sum += 1.0 / best_rank

                        # Graded relevance for NDCG@3: exact doc+section=2, exact doc=1, other=0
                        dcg = 0.0
                        for r_idx, h in enumerate(hits, start=1):
                            rel = 0
                            if h["doc_id"] == target_doc:
                                rel = 2 if (target_sec and h["section"] == target_sec) else 1
                            if rel > 0:
                                dcg += (2**rel - 1) / math.log2(r_idx + 1)
                        ideal_rel = 2 if target_sec else 1
                        idcg = (2**ideal_rel - 1) / math.log2(2)
                        ndcg_sum += min(1.0, dcg / idcg)

                    if hits and hits[0]["doc_id"] == target_doc and (not target_sec or hits[0]["section"] == target_sec):
                        section_top1 += 1

                strategy_reports[st] = {
                    "doc_recall_at_3_pct": round(doc_recall_at_3 / max(1, pos_total) * 100.0, 1),
                    "section_top1_acc_pct": round(section_top1 / max(1, pos_total) * 100.0, 1),
                    "mrr": round(mrr_sum / max(1, pos_total), 4),
                    "ndcg_at_3": round(ndcg_sum / max(1, pos_total), 4),
                    "safe_refusal_acc_pct": round(refusal_correct / max(1, refusal_total) * 100.0, 1),
                    "rbac_leaks": rbac_leak_count,
                }
        finally:
            svc.close()

    return {
        "total_cases": len(cases),
        "strategies": strategy_reports,
    }


def main() -> None:
    report = run_ablation_benchmark()
    print("=" * 84)
    print(f"  Domain RAG Studio · Retrieval Ablation Study ({report['total_cases']} Golden Cases)")
    print("=" * 84)
    print(f"  {'Strategy':<20} | {'Recall@3':>8} | {'Sec Top1':>8} | {'MRR':>7} | {'NDCG@3':>7} | {'Refusal':>8} | {'RBAC Leaks':>10}")
    print("-" * 84)
    for st, m in report["strategies"].items():
        print(
            f"  {st:<20} | {m['doc_recall_at_3_pct']:>7.1f}% | {m['section_top1_acc_pct']:>7.1f}% | "
            f"{m['mrr']:>7.4f} | {m['ndcg_at_3']:>7.4f} | {m['safe_refusal_acc_pct']:>7.1f}% | {m['rbac_leaks']:>10}"
        )
    print("=" * 84)


if __name__ == "__main__":
    main()
