from pathlib import Path
from unittest.mock import Mock

import pandas as pd
from streamlit.testing.v1 import AppTest

import common.config
from analysis_agent.agent import AnalysisAgent
from common.config import Settings
from common.errors import PilotError
from common.storage import MarketStore
from nifty_agent.agent import NiftyAgent
from common.llm import LLMClient

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_empty_ui_provider_choices_and_no_secret_widgets(tmp_path, monkeypatch):
    monkeypatch.setattr(common.config, "DATA", tmp_path)
    monkeypatch.setattr(Settings, "load", classmethod(lambda cls: Settings()))
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    assert len(app.tabs) == 3
    for key in ("provider_nifty", "provider_analysis", "provider_rag"):
        assert app.selectbox(key=key).options == ["Groq", "OpenAI"]
    assert all(button.key != "nifty_summarize" for button in app.button)
    assert not app.text_input
    assert all(button.key != "summarize_analysis" for button in app.button)
    app.selectbox(key="provider_analysis").select("OpenAI").run()
    assert app.selectbox(key="provider_nifty").value == "Groq"
    assert app.selectbox(key="provider_rag").value == "Groq"
    assert not app.exception


def test_ui_calculates_and_renders_saved_history(tmp_path, monkeypatch, prices, now):
    monkeypatch.setattr(common.config, "DATA", tmp_path)
    monkeypatch.setattr(Settings, "load", classmethod(lambda cls: Settings()))
    market = MarketStore(tmp_path)
    market.save_history("TEST.NS", prices)
    snapshot = {"fetched_at": now.isoformat(), "membership": {"fetched_at": now.isoformat()},
                "history_refreshed": ["TEST.NS"], "warnings": [], "quotes": [
                    {"symbol": "TEST.NS", "company": "Test", "industry": "Test", "price": 150.,
                     "change_pct": 1., "as_of": "2026-10-23", "status": "Previous session"}]}
    market.save_snapshot(snapshot)
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    app.button(key="build_analysis").click().run()
    assert not app.exception
    assert (tmp_path / "analysis_report.json").exists()
    assert app.button(key="summarize_analysis").disabled
    app.radio(key="days").set_value(90).run()
    assert not app.exception
    assert app.selectbox(key="chart_symbol").value == "TEST.NS"
    app.radio[1].set_value("Candles and volume").run()
    assert not app.exception
    # Refresh invalidates derived reports so old summaries cannot be reused.
    monkeypatch.setattr(NiftyAgent, "refresh", lambda self: snapshot)
    app.button(key="refresh").click().run()
    assert not app.exception
    assert not (tmp_path / "analysis_report.json").exists()


def test_ui_shows_safe_provider_error_and_can_retry(tmp_path, monkeypatch, now):
    monkeypatch.setattr(common.config, "DATA", tmp_path)
    monkeypatch.setattr(Settings, "load", classmethod(lambda cls: Settings(groq_api_key="test-secret")))
    MarketStore(tmp_path).save_snapshot({
        "fetched_at": now.isoformat(), "membership": {"fetched_at": now.isoformat()},
        "history_refreshed": [], "warnings": [], "quotes": [{
            "symbol": "TEST.NS", "company": "Test", "price": 150., "status": "Previous session"}]})
    completion = Mock(side_effect=PilotError("Groq cannot access the configured model."))
    monkeypatch.setattr(LLMClient, "complete", completion)
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.button(key="nifty_summarize").click().run()
    assert not app.exception
    assert "configured model" in app.error[0].value
    completion.side_effect = None
    completion.return_value = "Test snapshot summary"
    app.button(key="nifty_summarize").click().run()
    assert not app.exception
    assert not app.error
    assert any("Test snapshot summary" in item.value for item in app.markdown)
