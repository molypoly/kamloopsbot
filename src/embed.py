"""
embed.py - Embedding & Vector Store for AskKamloops
Takes parsed chunks, embeds them via Cohere embed-english-v3.0,
and stores everything in a local ChromaDB collection.
"""
import logging
logging.getLogger("chromadb").setLevel(logging.ERROR)
import os
import cohere
import chromadb
from chromadb.config import Settings
from pathlib import Path
from parse import parse_all_docs
from dotenv import load_dotenv
load_dotenv()
import time
import json
from datetime import datetime, timezone, timedelta

# ── Configuration ─────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent.parent / "data"
COLLECTION_NAME = "kamloops_bylaws"
EMBED_MODEL = "embed-english-v3.0"
COHERE_API_KEY = os.environ.get("COHERE_API_KEY")

co = cohere.Client(COHERE_API_KEY)

CHROMA_SETTINGS = Settings(anonymized_telemetry=False)

# B.C. adopted permanent year-round DST (UTC-7) starting March 8, 2026 --
# same fixed offset used elsewhere in the project (query.py, main.py).
BC_TZ = timezone(timedelta(hours=-7))

def bc_now() -> datetime:
    return datetime.now(BC_TZ)


def record_last_updated():
    """Write the current timestamp to data/last_updated.json -- read by
    app.py's /last-updated endpoint and shown in the frontend header, so
    visitors can see how current the bylaw data actually is."""
    DATA_DIR.mkdir(exist_ok=True)
    log_file = DATA_DIR / "last_updated.json"
    log_file.write_text(json.dumps({"timestamp": bc_now().isoformat()}))


# ── ChromaDB Setup ────────────────────────────────────────────────────────────

def get_collection():
    client = chromadb.PersistentClient(path=str(DATA_DIR), settings=CHROMA_SETTINGS)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )
    return collection

# ── Embedding ─────────────────────────────────────────────────────────────────

import time

MAX_RETRIES = 5

def embed_texts(texts: list[str]) -> list[list[float]]:
    texts = [t[:2000] for t in texts]
    for attempt in range(MAX_RETRIES):
        try:
            response = co.embed(
                texts=texts,
                model=EMBED_MODEL,
                input_type="search_document"
            )
            return response.embeddings
        except Exception as e:
            if "429" in str(e) or "rate limit" in str(e).lower():
                wait = min(60, (attempt + 1) * 15)
                print(f"  Rate limited — waiting {wait}s...")
                time.sleep(wait)
            else:
                raise
    raise Exception(f"Embedding failed after {MAX_RETRIES} attempts")

def embed_query(text: str) -> list[float]:
    """Embed a single query via Cohere."""
    response = co.embed(
        texts=[text[:2000]],
        model=EMBED_MODEL,
        input_type="search_query"
    )
    return response.embeddings[0]

# ── Load Chunks into ChromaDB ─────────────────────────────────────────────────

def load_chunks(chunks: list[dict], reset: bool = False):
    collection = get_collection()

    if reset:
        print("  Resetting collection...")
        client = chromadb.PersistentClient(path=str(DATA_DIR), settings=CHROMA_SETTINGS)
        client.delete_collection(COLLECTION_NAME)
        collection = get_collection()

    existing = collection.get()
    existing_ids = set(existing["ids"])
    new_chunks = [c for c in chunks if c["id"] not in existing_ids]

    if not new_chunks:
        print(f"  All {len(chunks)} chunks already in database, nothing to do.")
        return collection

    print(f"  Embedding {len(new_chunks)} new chunks...")
    print(f"  This may take a few minutes...\n")

    BATCH_SIZE = 50

    for i in range(0, len(new_chunks), BATCH_SIZE):
        batch = new_chunks[i:i + BATCH_SIZE]
        print(f"  [{i}/{len(new_chunks)}] embedding chunks...")

        try:
            embeddings = embed_texts([c["text"] for c in batch])
        except Exception as e:
            print(f"  [WARN] Batch {i} failed — {e}")
            continue

        collection.upsert(
            ids=[c["id"] for c in batch],
            embeddings=embeddings,
            documents=[c["text"] for c in batch],
            metadatas=[c["metadata"] for c in batch],
        )
        time.sleep(2)

    record_last_updated()
    print(f"\n  Done. Collection now has {collection.count()} chunks.")
    return collection

# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="Wipe and rebuild collection from scratch")
    args = parser.parse_args()

    print("Parsing documents...")
    chunks = parse_all_docs()

    print("\nLoading into ChromaDB...")
    load_chunks(chunks, reset=args.reset)