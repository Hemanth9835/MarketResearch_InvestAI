from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
import requests

from common.errors import PilotError
from common.storage import MarketStore
from nifty_agent.agent import (NiftyAgent, clean_prices, extract_ticker,
                               get_constituents, parse_constituents, quote_row)


def test_parse_official_list_and_reject_invalid(constituents_text):
    frame = parse_constituents(constituents_text)
    assert len(frame) == 50
    assert frame.iloc[0]["ticker"] == "TEST00.NS"
    for text in ("bad,data\n1,2", constituents_text.replace("TEST49", "TEST00"),
                 constituents_text.replace("TEST49", "../x")):
        with pytest.raises(ValueError):
            parse_constituents(text)


def test_fetch_cache_and_offline_fallback(tmp_path, constituents_text, now):
    store = MarketStore(tmp_path)
    response = Mock(text=constituents_text)
    get = Mock(return_value=response)
    first, meta, warnings = get_constituents(store, now, get)
    assert len(first) == 50 and not warnings
    get.reset_mock()
    get_constituents(store, now, get)
    get.assert_not_called()
    later = now.replace(day=25)
    result, old_meta, warnings = get_constituents(
        store, later, Mock(side_effect=requests.ConnectionError()))
    assert len(result) == 50 and warnings and old_meta == meta


def test_unavailable_constituents_fail_clearly(tmp_path, now):
    with pytest.raises(PilotError, match="official NIFTY"):
        get_constituents(MarketStore(tmp_path), now, Mock(side_effect=requests.Timeout()))


def test_multiindex_and_missing_ticker(prices):
    raw = pd.concat({"TEST00.NS": prices}, axis=1)
    pd.testing.assert_frame_equal(extract_ticker(raw, "TEST00.NS"), prices)
    pd.testing.assert_frame_equal(extract_ticker(raw.swaplevel(axis=1), "TEST00.NS"), prices)
    assert extract_ticker(raw, "MISSING.NS").empty
    assert extract_ticker(None, "MISSING.NS").empty


def test_clean_rejects_invalid_and_future_rows(prices, now):
    frame = prices.copy()
    frame.loc[frame.index[0], "Close"] = float("inf")
    frame.loc[frame.index[1], "Low"] = 900
    frame.loc[frame.index[2], "Volume"] = -1
    frame.loc[pd.Timestamp("2026-12-01")] = [100, 102, 99, 101, 100]
    result = clean_prices(frame, daily=True, now=now)
    assert len(result) == len(prices) - 3
    assert result.index.max().date() <= now.date()


def test_previous_session_not_presented_as_today(prices, now):
    company = {"ticker": "TEST00.NS", "Company Name": "Test", "Industry": "Test"}
    row = quote_row(company, pd.DataFrame(), prices, now)
    assert row["status"] == "Previous session (daily)"
    assert row["price"] == 150 and row["change_pct"] > 0
    intraday = prices.tail(1).copy()
    intraday.index = pd.DatetimeIndex(["2026-10-24 11:55"], tz="Asia/Kolkata")
    row = quote_row(company, intraday, prices, now)
    assert row["status"] == "Today (delayed)"
    assert quote_row(company, pd.DataFrame(), pd.DataFrame(), now)["price"] is None


def test_refresh_persist_and_partial_failure(tmp_path, constituents_text, prices, now):
    raw = pd.concat({f"TEST{i:02}.NS": prices for i in range(49)}, axis=1)
    downloader = Mock(side_effect=[raw, pd.DataFrame()])
    agent = NiftyAgent(MarketStore(tmp_path), downloader, Mock(return_value=Mock(text=constituents_text)))
    snapshot = agent.refresh(now)
    assert len(snapshot["quotes"]) == 50
    assert len(snapshot["history_refreshed"]) == 49
    assert snapshot["quotes"][-1]["status"] == "Unavailable"
    assert agent.store.load_snapshot() == snapshot
    assert len(agent.store.load_history("TEST00.NS")) == len(prices)
    agent.downloader = Mock(side_effect=RuntimeError("private response"))
    cached = agent.refresh(now)
    assert len(cached["history_cached"]) == 49
    assert len(cached["history_refreshed"]) == 0
    assert "private response" not in str(cached)


def test_path_traversal_rejected(tmp_path):
    with pytest.raises(ValueError):
        MarketStore(tmp_path).history_path("../../secret")


def test_nifty_summary_uses_timestamp_evidence():
    llm = Mock()
    llm.complete.return_value = "Summary"
    result = NiftyAgent.summarize(None, {"quotes": [{"symbol": "TEST.NS", "status": "Previous session"}]}, llm)
    assert result == "Summary"
    assert "Previous session" in llm.complete.call_args.args[0]
