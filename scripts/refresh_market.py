"""Fetch and persist all 50 stocks. Run from the project directory."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.errors import PilotError
from common.storage import write_json
from nifty_agent.agent import NiftyAgent


def main():
    agent = NiftyAgent()
    try:
        snapshot = agent.refresh()
    except PilotError as error:
        print(str(error))
        return 1
    result = {"fetched_at": snapshot["fetched_at"],
              "constituents": len(snapshot["quotes"]),
              "quotes_available": sum(q["price"] is not None for q in snapshot["quotes"]),
              "history_refreshed": len(snapshot["history_refreshed"]),
              "history_cached": len(snapshot["history_cached"]),
              "warnings": snapshot["warnings"]}
    write_json(agent.store.root / "reports" / "market_refresh.json", result)
    print(json.dumps(result, indent=2))
    return 0 if result["history_refreshed"] == 50 else 1


if __name__ == "__main__":
    raise SystemExit(main())
