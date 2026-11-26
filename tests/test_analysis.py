import json
from types import SimpleNamespace
from unittest.mock import Mock

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from analysis_agent.agent import AnalysisAgent, metrics, numeric_payload, price_window
from analysis_agent.charts import (candle_volume_chart, comparison_chart, correlation_heatmap,
                                   drawdown_chart, figure_png, return_distribution, trend_chart)
from common.errors import PilotError
from common.storage import MarketStore, read_json


def test_calendar_windows_exclude_future_and_count_sessions(prices, now):
    for days in (30, 90):
        frame = price_window(prices, days, now)
        assert frame.index.min() >= pd.Timestamp(now.date()) - pd.Timedelta(days=days - 1)
        assert frame.index.max().date() <= now.date()
        assert len(frame) < days
    with pytest.raises(ValueError):
        price_window(prices, 60, now)


def test_metrics_known_returns_drawdown_and_flat_prices(prices, now):
    result = metrics(prices, 90, now)
    window = price_window(prices, 90, now)
    expected = (window.Close.iloc[-1] / window.Close.iloc[0] - 1) * 100
    assert result["return_pct"] == pytest.approx(expected, abs=0.0001)
    assert result["max_drawdown_pct"] == 0
    assert result["trend"] == "above moving average"
    assert result["coverage"] == "adequate"
    flat = prices.copy()
    flat["Close"] = 100.
    result = metrics(flat, 90, now)
    assert result["return_pct"] == result["annualized_volatility_pct"] == 0
    assert result["trend"] == "at moving average"
    declining = prices.copy()
    declining["Close"] = prices.Close.iloc[::-1].to_numpy()
    result = metrics(declining, 30, now)
    assert result["max_drawdown_pct"] < 0 and result["trend"] == "below moving average"


def test_empty_partial_stale_and_no_fabrication(prices, now):
    assert metrics(pd.DataFrame(), 30, now)["return_pct"] is None
    result = metrics(prices.tail(1), 30, now)
    assert result["sessions"] == 1 and result["return_pct"] is None
    assert result["coverage"] == "partial"
    stale = metrics(prices.iloc[:-10], 30, now)
    assert stale["coverage"] == "stale"
    assert stale["sma20"] is not None


def test_agent_persistence_numeric_summary_and_nifty_handoff(tmp_path, prices, now):
    store = MarketStore(tmp_path)
    store.save_history("TEST.NS", prices)
    snapshot = {"fetched_at": now.isoformat(), "quotes": [{"symbol": "TEST.NS", "company": "Test"}]}
    store.save_snapshot(snapshot)
    agent = AnalysisAgent(store)
    report = agent.build_report(as_of=now)
    assert report["stocks"][0]["windows"]["90"]["sessions"] > 40
    payload = json.loads(numeric_payload(report))
    assert len(payload["stocks"]) == 2
    assert payload["columns"][0:2] == ["symbol", "calendar_days"]
    assert payload["stocks"][0][0] == "TEST.NS"
    assert "base64" not in numeric_payload(report)
    llm = Mock(provider="Groq", settings=SimpleNamespace(model=lambda _: "test-model"))
    llm.complete.return_value = "Test grounded analysis"
    agent.summarize(report, llm)
    saved = read_json(tmp_path / "analysis_report.json")
    assert saved["llm_summaries"]["Groq"]["text"] == "Test grounded analysis"
    assert saved["history_fingerprint"] == report["history_fingerprint"]
    agent.summarize_image(b"png-test", llm)
    assert llm.complete.call_args.kwargs["png"] == b"png-test"


def test_analysis_requires_nifty_snapshot(tmp_path):
    with pytest.raises(PilotError, match="NIFTY"):
        AnalysisAgent(MarketStore(tmp_path)).build_report()


def test_every_chart_has_real_data_and_png(prices, now):
    trend = trend_chart(prices, "TEST.NS", 30, now)
    assert len(trend.data) == 3
    assert len(trend.data[0].x) == len(price_window(prices, 30, now))
    candle = candle_volume_chart(prices, "TEST.NS", 90, now)
    assert len(candle.data) == 2
    comparison = comparison_chart({"TEST.NS": prices}, 90, now)
    assert comparison.data[0].y[0] == 100
    for fig in [return_distribution(prices, 30, now), drawdown_chart(prices, 90, now),
                correlation_heatmap({"TEST.NS": prices, "OTHER.NS": prices * 2}, 90, now),
                correlation_heatmap({}, 30, now)]:
        assert figure_png(fig).startswith(b"\x89PNG")
        plt.close(fig)
