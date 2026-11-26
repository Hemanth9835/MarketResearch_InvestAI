"""Explicit live checks of all agents and image transport. Uses paid API calls."""
import argparse
import io
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analysis_agent.agent import AnalysisAgent
from analysis_agent.charts import return_distribution
from common.config import DATA, Settings
from common.errors import PilotError
from common.llm import LLMClient
from common.storage import MarketStore, write_json
from nifty_agent.agent import IST, NiftyAgent
from rag_agent.agent import RAGAgent
from rag_agent.books import BookStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=["OpenAI", "Groq", "both"], default="both")
    args = parser.parse_args()
    settings = Settings.load()
    market = MarketStore(DATA)
    snapshot = market.load_snapshot()
    if not snapshot or len(snapshot["quotes"]) != 50:
        raise PilotError("Refresh all 50 stocks before running the live workflow check.")
    analysis = AnalysisAgent(market)
    report = analysis.build_report(snapshot)
    books = BookStore(DATA)
    figure = return_distribution(market.load_history(snapshot["quotes"][0]["symbol"]),
                                 30, datetime.fromisoformat(report["as_of"]))
    image = io.BytesIO()
    figure.savefig(image, format="png", dpi=90)
    plt.close(figure)
    results = []
    providers = ["OpenAI", "Groq"] if args.provider == "both" else [args.provider]
    for provider in providers:
        result = {"provider": provider, "checks": {}}
        llm = LLMClient(provider, settings)
        try:
            steps = [
                ("nifty_summary", lambda: NiftyAgent(market).summarize(snapshot, llm)),
                ("analysis_summary", lambda: analysis.summarize(report, llm)),
                ("rag_research", lambda: RAGAgent(books).analyze(
                    "Compare the supplied short-term trend candidates and long-term research starting points. "
                    "Use the book excerpts, cite their supplied [B1] style IDs, and explain missing evidence.", report, llm)),
                ("vision_summary", lambda: analysis.summarize_image(image.getvalue(), llm)),
            ]
            for name, run in steps:
                # The verified Groq account has an 8,000 TPM limit. Space the
                # explicit test calls across windows instead of exhausting it.
                if provider == "Groq" and result["checks"]:
                    print("Waiting 60 seconds for the Groq token window...", flush=True)
                    time.sleep(60)
                print(f"Checking {provider}: {name}...", flush=True)
                output = run()
                if isinstance(output, str) and not output.strip():
                    raise PilotError("No answer returned.")
                write_json(DATA / "reports" / f"live_{provider.lower()}_{name}.json", {"output": output})
                result["checks"][name] = True
            result["ok"] = True
        except PilotError as error:
            result.update(ok=False, reason=str(error))
        finally:
            if llm.client is not None:
                llm.client.close()
        results.append(result)
        write_json(DATA / "reports/live_workflow_checks.json", {
            "checked_at": datetime.now(IST).isoformat(), "snapshot_at": snapshot["fetched_at"],
            "analysis_at": report["as_of"], "stocks": len(report["stocks"]),
            "book_vectors": books.collection.count(), "results": results})
        print(json.dumps(result), flush=True)
    return 0 if all(result["ok"] for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
