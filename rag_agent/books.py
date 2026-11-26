"""Page-aware PDF chunking and persistent local semantic vectors."""
import hashlib
import math
import re
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from pypdf import PdfReader

from common.config import DATA
from common.errors import PilotError
from common.storage import read_json, write_json

CHUNK_SIZE = 700
CHUNK_OVERLAP = 100
CHUNK_VERSION = "page-700-100-v1"
COLLECTION = "investing_books_minilm_v1"


def chunk_page(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    if size < 50 or overlap < 0 or overlap >= size:
        raise ValueError("Chunk size must be >= 50 and 0 <= overlap < size.")
    text = re.sub(r"\s+", " ", text).strip()
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + size // 2, end)
            if boundary > start:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            yield start, chunk
        if end == len(text):
            break
        start = max(start + 1, end - overlap)


def extract_book(path):
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    try:
        reader = PdfReader(path)
        chunks, sparse_pages, chars = [], [], 0
        for page_number, page in enumerate(reader.pages, 1):
            text = re.sub(r"\s+", " ", page.extract_text() or "").strip()
            chars += len(text)
            if len(text) < 40:
                sparse_pages.append(page_number)
                continue  # Typically covers / blank pages; recorded for review.
            for offset, chunk in chunk_page(text):
                identity = f"{path.name}|{digest}|{CHUNK_VERSION}|{page_number}|{offset}"
                chunks.append({"id": hashlib.sha256(identity.encode()).hexdigest(),
                               "text": chunk,
                               "metadata": {"source": path.name, "page": page_number,
                                            "offset": offset, "file_sha256": digest,
                                            "chunk_version": CHUNK_VERSION}})
        if chars < 1000 or not chunks:
            raise PilotError(f"{path.name}: too little extractable text. OCR is required before ingestion.")
        report = {"source": path.name, "sha256": digest, "pages": len(reader.pages),
                  "extracted_characters": chars, "chunks": len(chunks),
                  "sparse_or_blank_pages": sparse_pages, "chunk_version": CHUNK_VERSION}
        return chunks, report
    except PilotError:
        raise
    except Exception:
        raise PilotError(f"Cannot read {path.name}. Check that the PDF is readable and not password protected.") from None


class BookStore:
    def __init__(self, root=DATA, embedder=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self.client = chromadb.PersistentClient(
            path=str(self.root / "chroma"),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        # Supply embeddings explicitly: no hidden OpenAI calls or automatic model changes.
        self.collection = self.client.get_or_create_collection(
            COLLECTION, embedding_function=None,
            metadata={"hnsw:space": "cosine", "embedding_model": "all-MiniLM-L6-v2", "dimension": 384},
        )

    def embed(self, texts):
        if self.embedder is None:
            self.embedder = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])
            # Keep the downloaded model with the project, not in the user's global cache.
            self.embedder.DOWNLOAD_PATH = self.root / "models" / "all-MiniLM-L6-v2"
        try:
            return self.embedder(texts)
        except Exception:
            raise PilotError("Local embedding model failed. On first use it needs an internet download; "
                             "check connectivity and available disk space, then retry.") from None

    def ingest(self, paths, progress=None):
        paths = [Path(p) for p in paths]
        if not paths:
            raise PilotError("No PDF books found in data/books.")
        if len({p.name for p in paths}) != len(paths):
            raise PilotError("Book filenames must be unique.")
        manifest_path = self.root / "ingestion_manifest.json"
        manifest = read_json(manifest_path, {"embedding_model": "all-MiniLM-L6-v2", "dimension": 384, "books": {}})
        for path in paths:
            chunks, report = extract_book(path)
            source = path.name
            existing = self.collection.get(where={"source": source}, include=["metadatas"])
            if (manifest["books"].get(source, {}).get("sha256") == report["sha256"]
                    and manifest["books"][source].get("chunk_version") == CHUNK_VERSION
                    and set(existing["ids"]) == {c["id"] for c in chunks}):
                if progress:
                    progress(f"Already indexed: {source} ({len(chunks)} chunks)")
                continue
            for start in range(0, len(chunks), 64):
                batch = chunks[start:start + 64]
                self.collection.upsert(
                    ids=[c["id"] for c in batch], documents=[c["text"] for c in batch],
                    metadatas=[c["metadata"] for c in batch],
                    embeddings=self.embed([c["text"] for c in batch]),
                )
                if progress:
                    progress(f"{source}: {min(start + 64, len(chunks))}/{len(chunks)} chunks")
            obsolete = set(existing["ids"]) - {c["id"] for c in chunks}
            if obsolete:
                self.collection.delete(ids=sorted(obsolete))
            manifest["books"][source] = report
            write_json(manifest_path, manifest)
        manifest["total_vectors"] = self.collection.count()
        write_json(manifest_path, manifest)
        return manifest

    def search(self, question, top_k=6):
        question = question.strip()
        if not question:
            raise PilotError("Enter a research question.")
        if not self.collection.count():
            raise PilotError("The book database is empty. Index the supplied PDFs first.")
        if not 1 <= top_k <= 12:
            raise ValueError("Retrieve between 1 and 12 passages.")
        # Give the small book library a balanced voice: one book should not occupy
        # all six slots simply because it repeats the question's vocabulary.
        sources = read_json(self.root / "ingestion_manifest.json", {"books": {}})["books"]
        sources = sources or {None: {"chunks": self.collection.count()}}
        per_book = math.ceil(top_k / len(sources))
        embedding = self.embed([question[:2000]])
        passages = []
        for source, item in sources.items():
            result = self.collection.query(query_embeddings=embedding,
                                           n_results=min(per_book, item["chunks"]),
                                           where={"source": source} if source else None,
                                           include=["documents", "metadatas", "distances"])
            passages.extend({"id": identity, "text": text, "source": metadata["source"],
                             "page": metadata["page"], "distance": round(float(distance), 4)}
                            for identity, text, metadata, distance in zip(
                                result["ids"][0], result["documents"][0],
                                result["metadatas"][0], result["distances"][0]))
        return sorted(passages, key=lambda p: p["distance"])[:top_k]
