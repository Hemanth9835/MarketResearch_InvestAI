from unittest.mock import Mock

from common.config import Settings
from common.errors import PilotError
from scripts.check_providers import check


def test_missing_key_does_not_make_a_network_request(monkeypatch):
    client = Mock()
    monkeypatch.setattr("scripts.check_providers.LLMClient", client)
    assert check("Groq", Settings())["reason"] == "missing_backend_key"
    client.assert_not_called()


def test_live_check_uses_application_client_and_closes_it(monkeypatch):
    llm = Mock()
    llm.complete.return_value = "OK"
    monkeypatch.setattr("scripts.check_providers.LLMClient", Mock(return_value=llm))
    assert check("Groq", Settings(groq_api_key="test"))["ok"]
    llm.complete.assert_called_once_with("Reply with OK only.", max_tokens=256)
    llm.client.close.assert_called_once()


def test_live_check_reports_only_sanitized_errors(monkeypatch):
    llm = Mock()
    llm.complete.side_effect = PilotError("Groq cannot access the configured model.")
    monkeypatch.setattr("scripts.check_providers.LLMClient", Mock(return_value=llm))
    result = check("Groq", Settings(groq_api_key="test"))
    assert not result["ok"]
    assert "configured model" in result["reason"]
    llm.client.close.assert_called_once()
