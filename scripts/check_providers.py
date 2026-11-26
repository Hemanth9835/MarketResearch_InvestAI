"""Small explicit live API checks. Never print keys or raw provider responses."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.config import DATA, Settings
from common.errors import PilotError
from common.llm import LLMClient
from common.storage import write_json


def check(provider, settings):
    result = {"provider": provider, "configured": settings.configured(provider)}
    if not result["configured"]:
        return {**result, "ok": False, "reason": "missing_backend_key"}
    llm = LLMClient(provider, settings)
    try:
        answer = llm.complete("Reply with OK only.", max_tokens=256)
        return {**result, "ok": bool(answer.strip()),
                "reason": "text_completion_checked"}
    except PilotError as error:
        # Only our sanitized application error is safe to display.
        return {**result, "ok": False, "reason": str(error)}
    finally:
        llm.client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=["OpenAI", "Groq", "both"], default="both")
    args = parser.parse_args()
    settings = Settings.load()
    providers = ["OpenAI", "Groq"] if args.provider == "both" else [args.provider]
    results = [check(provider, settings) for provider in providers]
    write_json(DATA / "reports/provider_checks.json", results)
    print(json.dumps(results, indent=2))
    return 0 if all(result["ok"] for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
