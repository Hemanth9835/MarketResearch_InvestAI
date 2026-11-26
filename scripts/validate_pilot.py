"""Verify the real local market cache and all supplied book vectors; no LLM key needed."""
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis_agent.agent import AnalysisAgent
from common.config import DATA
from common.storage import MarketStore, read_json, write_json
from nifty_agent.agent import IST
from rag_agent.books import BookStore


def main():
    market = MarketStore(DATA)
    snapshot = market.load_snapshot()
    if not snapshot or len(snapshot["quotes"]) != 50:
        raise SystemExit("Missing 50-stock market snapshot. Run scripts/refresh_market.py first.")
    report = AnalysisAgent(market).build_report(snapshot)
    print("Validated 50-stock cache and calculated chart metrics.", flush=True)
    books = BookStore(DATA)
    print("Opened local book index.", flush=True)
    manifest = read_json(DATA / "ingestion_manifest.json", {})
    checks = {"50_constituents": len(snapshot["quotes"]) == 50,
              "50_histories": all(not market.load_history(q["symbol"]).empty for q in snapshot["quotes"]),
              "50_analysis_rows": len(report["stocks"]) == 50,
              "30_and_90_day_metrics": all(set(s["windows"]) == {"30", "90"} for s in report["stocks"]),
              "books_indexed": len(manifest.get("books", {})) >= 3}
    retrieval_checks = []
    for source, item in manifest.get("books", {}).items():
        print(f"Verifying vectors and retrieval: {source}", flush=True)
        records = books.collection.get(where={"source": source}, include=["metadatas"])
        correct_count = len(records["ids"]) == item["chunks"]
        correct_hash = all(m["file_sha256"] == item["sha256"] for m in records["metadatas"])
        query = books.collection.query(
            query_embeddings=books.embed(["long term investment business quality margin of safety"]),
            n_results=2, where={"source": source}, include=["documents", "metadatas"])
        correct_retrieval = bool(query["ids"][0]) and all(
            m["source"] == source and 1 <= m["page"] <= item["pages"] for m in query["metadatas"][0])
        checks[f"book:{source}"] = correct_count and correct_hash and correct_retrieval
        retrieval_checks.append({"source": source, "pages": item["pages"], "vectors": len(records["ids"]),
                                 "sample_retrieved_pdf_pages": [m["page"] for m in query["metadatas"][0]]})
    sample = books.collection.get(limit=5, include=["embeddings"])["embeddings"]
    checks["real_384_dimension_vectors"] = bool(len(sample)) and all(len(v) == 384 and np.isfinite(v).all() for v in sample)
    checks["manifest_matches_vector_count"] = books.collection.count() == manifest.get("total_vectors")
    audit = {"checked_at": datetime.now(IST).isoformat(), "checks": checks,
             "all_passed": all(checks.values()), "book_retrieval": retrieval_checks,
             "total_vectors": books.collection.count(),
             "llm_live_calls": "Not run by this offline audit. See provider_checks.json and live_workflow_checks.json for explicit live checks.",
             "note": "This verifies local integration and retrieval, not stock forecasts or model answer quality."}
    write_json(DATA / "reports" / "integration_audit.json", audit)
    print(json.dumps(audit, indent=2))
    return 0 if audit["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
