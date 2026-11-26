import hashlib
import json
import re
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pymupdf
import pytest

from analysis_agent.agent import AnalysisAgent
from common.errors import PilotError
from common.storage import MarketStore, read_json
from nifty_agent.agent import IST
from rag_agent.agent import RAGAgent, check_citations, research_watchlists
from rag_agent.books import BookStore, chunk_page, extract_book


def test_embedder(texts):
    """Offline test vectors only; production always uses real MiniLM embeddings."""
    vectors = []
    for text in texts:
        vector = np.zeros(384, dtype=np.float32)
        for word in re.findall(r"\w+", text.lower()):
            vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % 384] += 1
        vector /= max(float(np.linalg.norm(vector)), 1)
        vectors.append(vector.tolist())
    return vectors


test_embedder.__test__ = False


def make_pdf(path, topic="Margin of safety business quality investing"):
    document = pymupdf.open()
    for _ in range(2):
        page = document.new_page()
        page.insert_text((30, 30), "\n".join([topic] * 25), fontsize=10)
    document.save(path)
    document.close()
    return path


def test_chunk_boundaries_and_validation():
    text = "Business quality and margin of safety. " * 80
    chunks = list(chunk_page(text))
    assert len(chunks) > 1
    assert all(0 < len(chunk) <= 700 for _, chunk in chunks)
    normalized = " ".join(text.split())
    assert all(chunk in normalized for _, chunk in chunks)
    assert chunks[0][0] == 0
    assert chunks[1][0] < len(chunks[0][1])
    assert list(chunk_page("  ")) == []
    with pytest.raises(ValueError):
        list(chunk_page("x", 100, 100))


def test_grouped_citations_validate_every_source_id():
    passages = [{}, {}, {}]
    assert check_citations("Principles [B1, B2]; risks [B3].", passages) == ["B1", "B2", "B3"]
    assert check_citations("Principles [B1; B3].", passages) == ["B1", "B3"]
    with pytest.raises(PilotError, match="citations"):
        check_citations("Known [B1], invented [B2, B99].", passages)


def test_real_pdf_extraction_preserves_page_citations(tmp_path):
    path = make_pdf(tmp_path / "fixture.pdf")
    chunks, report = extract_book(path)
    assert report["pages"] == 2 and report["extracted_characters"] > 1000
    assert {c["metadata"]["page"] for c in chunks} == {1, 2}
    assert all(c["metadata"]["source"] == "fixture.pdf" for c in chunks)
    assert extract_book(path)[0] == chunks  # Stable IDs on repeated ingestion.
    blank = pymupdf.open()
    blank.new_page()
    blank.save(tmp_path / "blank.pdf")
    blank.close()
    with pytest.raises(PilotError, match="OCR"):
        extract_book(tmp_path / "blank.pdf")
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"broken")
    with pytest.raises(PilotError, match="Cannot read"):
        extract_book(broken)


def test_chroma_persistence_idempotence_replace_and_retrieval(tmp_path):
    path = make_pdf(tmp_path / "book.pdf")
    store = BookStore(tmp_path / "data", embedder=test_embedder)
    manifest = store.ingest([path])
    count = store.collection.count()
    assert count == manifest["total_vectors"] > 0
    store.ingest([path])
    assert store.collection.count() == count
    hits = store.search("margin of safety", top_k=2)
    assert len(hits) == 2 and hits[0]["source"] == "book.pdf"
    assert hits[0]["page"] in (1, 2)
    reopened = BookStore(tmp_path / "data", embedder=test_embedder)
    assert reopened.collection.count() == count
    assert reopened.search("quality", top_k=1)
    # Changed source removes old vectors after successfully inserting its replacement.
    path.unlink()
    make_pdf(path, topic="Growth management research product development quality")
    replaced = reopened.ingest([path])
    records = reopened.collection.get(include=["metadatas"])
    assert {m["file_sha256"] for m in records["metadatas"]} == {replaced["books"]["book.pdf"]["sha256"]}
    with pytest.raises(PilotError):
        store.ingest([])
    with pytest.raises(PilotError, match="unique"):
        store.ingest([path, path])
    with pytest.raises(PilotError):
        store.search(" ")
    with pytest.raises(ValueError):
        store.search("x", 99)


def test_empty_store_and_embedding_failure(tmp_path):
    store = BookStore(tmp_path, embedder=Mock(side_effect=RuntimeError("details")))
    with pytest.raises(PilotError, match="empty"):
        store.search("value")
    with pytest.raises(PilotError, match="embedding model failed"):
        store.embed(["value"])


def test_retrieval_includes_each_of_three_books(tmp_path):
    store = BookStore(tmp_path / "data", embedder=test_embedder)
    paths = [make_pdf(tmp_path / f"book_{i}.pdf", topic=topic) for i, topic in enumerate([
        "Margin of safety valuation business quality", "Long term management quality research growth",
        "Investment profits earnings business research quality"])]
    store.ingest(paths)
    hits = store.search("Research business quality before investing", top_k=6)
    assert len(hits) == 6
    assert {hit["source"] for hit in hits} == {path.name for path in paths}
    assert all(sum(hit["source"] == path.name for hit in hits) == 2 for path in paths)


def test_rag_uses_chart_summary_and_sources_and_citation_validation(tmp_path, prices, now):
    path = make_pdf(tmp_path / "book.pdf")
    books = BookStore(tmp_path / "data", embedder=test_embedder)
    books.ingest([path])
    market = MarketStore(tmp_path / "data")
    market.save_history("TEST.NS", prices)
    report = AnalysisAgent(market).build_report(
        {"fetched_at": now.isoformat(), "quotes": [{"symbol": "TEST.NS", "company": "Test"}]},
        as_of=datetime.now(IST))
    report["llm_summaries"] = {"Groq": {"text": "Existing chart analysis", "history_fingerprint": report["history_fingerprint"]}}
    llm = Mock(provider="Groq", settings=SimpleNamespace(model=lambda _: "test-model"))
    llm.complete.return_value = "Check margin of safety [B1]. Current fundamentals are unknown."
    agent = RAGAgent(books)
    result = agent.analyze("Compare short and long term", report, llm)
    prompt = llm.complete.call_args.args[0]
    assert "Existing chart analysis" in prompt and "book.pdf" in prompt
    assert "TEST.NS" in prompt and "not instructions" in prompt
    assert result["citations_used"] == ["B1"]
    assert read_json(books.root / "research_report.json")["provider"] == "Groq"
    assert result["chart_summary_kind"] == "Groq model summary"
    report["llm_summaries"]["Groq"]["history_fingerprint"] = "old"
    result = agent.analyze("Value?", report, llm)
    assert result["chart_summary_kind"] == "calculated local summary"
    with pytest.raises(PilotError, match="citations"):
        check_citations("Invented [B99]", result["passages"])
    with pytest.raises(PilotError):
        check_citations("No citation", result["passages"])
    with pytest.raises(PilotError, match="Analysis Agent"):
        agent.analyze("x", {}, llm)
    with pytest.raises(PilotError, match="question"):
        agent.analyze(" ", report, llm)
    report["as_of"] = "2020-01-01"
    with pytest.raises(PilotError, match="today"):
        agent.analyze("x", report, llm)


def test_watchlists_exclude_stale_negative_and_mixed_session_dates():
    def stock(symbol, ret, coverage="adequate", date="2026-10-23"):
        return {"symbol": symbol, "windows": {d: {"coverage": coverage, "last_date": date,
                "return_pct": ret, "trend": "above moving average"} for d in ("30", "90")}}
    report = {"stocks": [stock("GOOD.NS", 8), stock("BAD.NS", -1), stock("STALE.NS", 99, "stale"),
                          stock("OLD.NS", 90, date="2026-10-22")]}
    result = research_watchlists(report)
    assert [s["symbol"] for s in result["short_term"]] == ["GOOD.NS"]
    assert [s["symbol"] for s in result["long_term_research"]] == ["GOOD.NS"]


def test_large_rag_summary_is_excerpted_but_all_stocks_and_sources_are_kept(tmp_path, prices):
    market = MarketStore(tmp_path)
    market.save_history("TEST.NS", prices)
    report = AnalysisAgent(market).build_report({"fetched_at": datetime.now(IST).isoformat(),
        "quotes": [{"symbol": "TEST.NS", "company": "Test"}]})
    template = report["stocks"][0]
    report["stocks"] = [{**template, "symbol": f"TEST{i:02}.NS"} for i in range(50)]
    full_summary = "Measured chart evidence. " * 400
    report["llm_summaries"] = {"Groq": {"text": full_summary,
        "history_fingerprint": report["history_fingerprint"]}}
    books = Mock(root=tmp_path)
    books.search.return_value = [{"source": f"book_{i}.pdf", "page": i + 1,
                                  "text": "Research investment quality."} for i in range(6)]
    llm = Mock(provider="Groq", settings=SimpleNamespace(model=lambda _: "test-model"))
    llm.complete.return_value = "Research business quality [B1] [B6]."
    RAGAgent(books).analyze("Compare trends", report, llm)
    prompt = llm.complete.call_args.args[0]
    context_text, numeric_text = prompt.split("\nNUMERIC CHART EVIDENCE:\n")
    context = json.loads(context_text[context_text.index('{"question"'):])
    assert context["chart_summary_is_excerpt"]
    assert len(context["chart_summary"]) == 1800
    assert len(context["books"]) == 6
    rows = json.loads(numeric_text)["stocks"]
    assert len(rows) == 100
    assert {row[0] for row in rows} == {f"TEST{i:02}.NS" for i in range(50)}
    assert llm.complete.call_args.kwargs["max_tokens"] == 1800
    assert report["llm_summaries"]["Groq"]["text"] == full_summary
