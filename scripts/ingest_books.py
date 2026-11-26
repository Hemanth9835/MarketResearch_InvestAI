"""Index PDFs from data/books, or copy explicit PDF paths there first."""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.config import DATA
from common.errors import PilotError
from rag_agent.books import BookStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdfs", nargs="*", type=Path)
    args = parser.parse_args()
    destination = DATA / "books"
    destination.mkdir(parents=True, exist_ok=True)
    for source in args.pdfs:
        if source.suffix.lower() != ".pdf" or not source.is_file():
            parser.error(f"Not a PDF file: {source.name}")
        target = destination / source.name
        if source.resolve() != target.resolve():
            shutil.copy2(source, target)
    try:
        store = BookStore()
        manifest = store.ingest(sorted(destination.glob("*.pdf")), progress=lambda text: print(text, flush=True))
        print(json.dumps(manifest, indent=2))
        # Actual semantic retrieval is part of the ingestion check.
        hits = store.search("margin of safety and long term business quality", top_k=3)
        print("Retrieval verified:", [(p["source"], p["page"]) for p in hits])
        return 0
    except PilotError as error:
        print(str(error))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
