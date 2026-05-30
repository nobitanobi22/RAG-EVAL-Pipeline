"""
Ingestion pipeline: load documents → chunk → embed → upsert to Qdrant.

Supports: plain text, PDF, markdown files.
Chunking: recursive character splitter with overlap for context continuity.
Embedding: OpenAI text-embedding-3-small (1536-dim, cheapest + best ratio).
Vector store: Qdrant (local in-memory OR cloud via URL).

Usage:
    python ingest.py --docs ./docs --collection my_kb
    python ingest.py --docs ./docs --collection my_kb --qdrant_url http://localhost:6333
"""

import os
import argparse
import hashlib
from pathlib import Path
from typing import List, Dict

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams, Distance, PointStruct, OptimizersConfigDiff
)


EMBED_MODEL   = "text-embedding-3-small"
EMBED_DIM     = 1536
CHUNK_SIZE    = 512     # characters
CHUNK_OVERLAP = 64      # characters


def load_file(path: Path) -> str:
    """Load a text file. Handles .txt, .md, basic .pdf via pdfplumber if installed."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        try:
            import pdfplumber
            with pdfplumber.open(path) as pdf:
                return "\n".join(page.extract_text() or "" for page in pdf.pages)
        except ImportError:
            print(f"  pdfplumber not installed, skipping {path.name}")
            return ""
    else:
        return path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text: str, source: str,
               size: int = CHUNK_SIZE,
               overlap: int = CHUNK_OVERLAP) -> List[Dict]:
    """
    Recursive character chunker. Splits on paragraphs first, then sentences,
    then words, then characters — preserving semantic boundaries.
    Returns list of {text, source, chunk_id, char_start}.
    """
    # Split on double newline (paragraphs) first
    separators = ["\n\n", "\n", ". ", " ", ""]
    chunks = []

    def split(text: str, sep_idx: int, start_char: int):
        if len(text) <= size:
            chunks.append(text)
            return
        sep = separators[sep_idx] if sep_idx < len(separators) else ""
        parts = text.split(sep) if sep else list(text)
        current, cur_start = "", start_char
        for part in parts:
            candidate = current + (sep if current else "") + part
            if len(candidate) <= size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                    # Overlap: keep last `overlap` chars
                    current = current[-overlap:] + (sep if sep else "") + part
                else:
                    if sep_idx + 1 < len(separators):
                        split(part, sep_idx + 1, cur_start)
                        current = ""
                    else:
                        chunks.append(part[:size])
                        current = part[size - overlap:]
        if current:
            chunks.append(current)

    split(text.strip(), 0, 0)

    result = []
    for i, chunk in enumerate(chunks):
        chunk = chunk.strip()
        if len(chunk) < 30:        # skip tiny chunks
            continue
        chunk_id = hashlib.md5(f"{source}:{i}:{chunk[:20]}".encode()).hexdigest()
        result.append({
            "text":     chunk,
            "source":   source,
            "chunk_id": chunk_id,
            "chunk_idx": i,
        })
    return result


def embed_batch(client: OpenAI, texts: List[str],
                batch_size: int = 100) -> List[List[float]]:
    """Embed texts in batches. Returns list of embedding vectors."""
    embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp  = client.embeddings.create(model=EMBED_MODEL, input=batch)
        embeddings.extend([item.embedding for item in resp.data])
    return embeddings


def setup_collection(qclient: QdrantClient, collection: str):
    """Create Qdrant collection if it doesn't exist."""
    existing = [c.name for c in qclient.get_collections().collections]
    if collection not in existing:
        qclient.create_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
            optimizers_config=OptimizersConfigDiff(indexing_threshold=0),
        )
        print(f"Created collection: {collection}")
    else:
        print(f"Collection exists: {collection}")


def ingest(docs_dir: str, collection: str,
           qdrant_url: str = None, openai_key: str = None):
    """
    Full ingestion pipeline.
    1. Load all .txt / .md / .pdf files from docs_dir
    2. Chunk each document
    3. Embed all chunks in batches
    4. Upsert to Qdrant
    """
    oai   = OpenAI(api_key=openai_key or os.environ["OPENAI_API_KEY"])
    qc    = QdrantClient(url=qdrant_url) if qdrant_url else QdrantClient(":memory:")

    setup_collection(qc, collection)

    docs_path = Path(docs_dir)
    files     = list(docs_path.rglob("*.txt")) + \
                list(docs_path.rglob("*.md"))  + \
                list(docs_path.rglob("*.pdf"))

    if not files:
        print(f"No documents found in {docs_dir}")
        return qc

    all_chunks = []
    for fpath in files:
        print(f"  Loading: {fpath.name}")
        text   = load_file(fpath)
        chunks = chunk_text(text, str(fpath.name))
        all_chunks.extend(chunks)
        print(f"    → {len(chunks)} chunks")

    print(f"\nTotal chunks: {len(all_chunks)}")
    print("Embedding...")

    texts      = [c["text"] for c in all_chunks]
    embeddings = embed_batch(oai, texts)

    print("Upserting to Qdrant...")
    points = []
    for i, (chunk, vec) in enumerate(zip(all_chunks, embeddings)):
        points.append(PointStruct(
            id=i,
            vector=vec,
            payload={
                "text":      chunk["text"],
                "source":    chunk["source"],
                "chunk_idx": chunk["chunk_idx"],
                "chunk_id":  chunk["chunk_id"],
            }
        ))

    # Upsert in batches of 256
    for i in range(0, len(points), 256):
        qc.upsert(collection_name=collection, points=points[i:i+256])

    print(f"Ingested {len(points)} chunks into '{collection}'")
    return qc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs",        default="./docs")
    parser.add_argument("--collection",  default="my_kb")
    parser.add_argument("--qdrant_url",  default=None,
                        help="e.g. http://localhost:6333 (omit for in-memory)")
    args = parser.parse_args()
    ingest(args.docs, args.collection, args.qdrant_url)
