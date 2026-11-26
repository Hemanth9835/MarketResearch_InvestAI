"""Exercise all three agents in sequence, for both providers, without paid calls."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pandas as pd
import pytest
from openai import OpenAI

from analysis_agent.agent import AnalysisAgent
from common.config import Settings
from common.llm import LLMClient
from common.storage import MarketStore
from nifty_agent.agent import NiftyAgent
from rag_agent.agent import RAGAgent
from rag_agent.books import BookStore
from test_rag import make_pdf, test_embedder


@pytest.mark.parametrize("provider", ["OpenAI", "Groq"])
def test_full_nifty_analysis_rag_pipeline(tmp_path, constituents_text, prices, now, provider):
    market = MarketStore(tmp_path / "data")
    daily = pd.concat({f"TEST{i:02}.NS": prices for i in range(50)}, axis=1)
    nifty = NiftyAgent(market, Mock(side_effect=[daily, pd.DataFrame()]),
                       Mock(return_value=Mock(text=constituents_text)))
    snapshot = nifty.refresh(now)
    analysis = AnalysisAgent(market)
    report = analysis.build_report(snapshot)
    assert len(report["stocks"]) == 50
    requests_seen = []

    def respond(request):
        body = json.loads(request.content)
        requests_seen.append((str(request.url), body))
        prompt = body["messages"][1]["content"]
        answer = "Observed chart trends; current fundamentals unknown."
        if "NUMERIC CHART EVIDENCE" in prompt:
            answer = "Research business quality before investing [B1]. " + answer
        return httpx.Response(200, json={"id": "test", "object": "chat.completion", "created": 1,
                                       "model": "test", "choices": [{"index": 0,
                                       "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}]})

    url = "https://api.openai.com/v1" if provider == "OpenAI" else "https://api.groq.com/openai/v1"
    sdk = OpenAI(api_key="test-only", base_url=url, http_client=httpx.Client(transport=httpx.MockTransport(respond)))
    llm = LLMClient(provider, Settings(), sdk)
    assert nifty.summarize(snapshot, llm)
    analysis.summarize(report, llm)
    books = BookStore(market.root, embedder=test_embedder)
    books.ingest([make_pdf(tmp_path / "principles.pdf")])
    result = RAGAgent(books).analyze("How should we research these stocks?", report, llm)
    assert result["provider"] == provider and result["citations_used"] == ["B1"]
    assert result["chart_summary_kind"] == f"{provider} model summary"
    assert len(requests_seen) == 3
    assert all(endpoint == url + "/chat/completions" for endpoint, _ in requests_seen)
    assert "TEST49.NS" in requests_seen[-1][1]["messages"][1]["content"]
