#!/usr/bin/env python3
"""
Phase 3: Vectorize saved summaries_batch.json and upsert to Qdrant (Hugging Face Sentence Transformers only).

- Reads the Phase 1 JSON (list of entries created by your PDF pipeline)
- For each successful entry, builds a single dense text block:
    "<filename>\n\nUBS-style:\n{banking_lingo}\n\nGeneral:\n{general}"
- Uses a local Hugging Face sentence-transformers model (no external API)
- Creates/ensures a Qdrant collection with cosine distance
- Upserts in batches (idempotent) using a UUID (derived from entry["_id"]) as the point id
"""

import json
import math
import uuid
import logging
from typing import List, Dict, Any, Tuple

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from sentence_transformers import SentenceTransformer

# --------------------------
# HARD-CODED CONFIG
# --------------------------
# Qdrant Cloud or local.
QDRANT_URL         = "https://3fe64dad-b527-4818-aadc-d9dd1ab1f0e3.eu-central-1-0.aws.cloud.qdrant.io:6333"
QDRANT_API_KEY     = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.7msWbYBHWgXDz7iZfxAu1b-x1u3FwHYmCJCRM4mtCkk"
QDRANT_COLLECTION  = "news_summaries_vec"

# Path to the JSON produced by your Phase 1 pipeline
BATCH_JSON_PATH    = r"C:\Users\shouvik\Desktop\UBS_Zurich\data\summaries_batch.json"

# Sentence Transformers model (local)
#   - "sentence-transformers/all-MiniLM-L6-v2" (384-dim, fast)
#   - "sentence-transformers/all-MiniLM-L12-v2" (384-dim, a bit better)
#   - "intfloat/multilingual-e5-base" (768-dim, multilingual)
HF_MODEL_NAME      = "sentence-transformers/all-MiniLM-L6-v2"

# Upsert batch size
BATCH_SIZE         = 128

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("qdrant-push")


# --------------------------
# Embedding (HF local only)
# --------------------------
class HFLocalEmbedder:
    def __init__(self, model_name: str):
        log.info(f"Loading local SentenceTransformer: {model_name}")
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: List[str]) -> List[List[float]]:
        embs = self.model.encode(
            texts,
            normalize_embeddings=True,   # cosine-friendly
            show_progress_bar=False
        )
        return [e.tolist() for e in embs]


# --------------------------
# Utilities
# --------------------------
def to_qdrant_uuid(s: str) -> str:
    """
    Convert an arbitrary string (e.g., sha256 hex) into a stable UUIDv5 string.
    If it's already a valid UUID, return it unchanged.
    """
    try:
        return str(uuid.UUID(s))
    except Exception:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, s))


# --------------------------
# Qdrant helpers
# --------------------------
def ensure_collection(client: QdrantClient, collection: str, vector_size: int) -> None:
    """
    Create the collection if it doesn't exist. Uses cosine distance.
    If collection exists with incompatible vector size, Qdrant will error on upsert — recreate manually if needed.
    """
    try:
        client.get_collection(collection_name=collection)
        log.info(f"Collection '{collection}' already exists.")
        return
    except Exception:
        pass

    log.info(f"Creating collection '{collection}' with size={vector_size} (cosine)")
    client.create_collection(
        collection_name=collection,
        vectors_config=qmodels.VectorParams(
            size=vector_size,
            distance=qmodels.Distance.COSINE,
        ),
        optimizers_config=qmodels.OptimizersConfigDiff(default_segment_number=2),
    )


def upsert_batch(
    client: QdrantClient,
    collection: str,
    ids: List[str],
    vectors: List[List[float]],
    payloads: List[Dict[str, Any]]
) -> None:
    points = [
        qmodels.PointStruct(
            id=to_qdrant_uuid(ids[i]),   # convert sha256 -> UUID
            vector=vectors[i],
            payload=payloads[i],
        )
        for i in range(len(ids))
    ]
    client.upsert(collection_name=collection, points=points, wait=True)


# --------------------------
# JSON → content
# --------------------------
def load_entries(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("summaries_batch.json must contain a list")
    return data

def build_text_and_payload(entry: Dict[str, Any]) -> Tuple[str, Dict[str, Any], str]:
    """
    Returns: (text_for_embedding, payload, qdrant_id_source_string)
    Skips entries that have errors or missing summaries by raising ValueError.
    """
    if entry.get("error") or not entry.get("_id"):
        raise ValueError("Errored or missing _id")

    src = entry.get("source", {}) or {}
    sums = entry.get("summaries", {}) or {}
    banking = (sums.get("banking_lingo") or "").strip()
    general = (sums.get("general") or "").strip()

    if not (banking or general):
        raise ValueError("No summaries to index")

    filename = src.get("filename") or "unknown"
    path = src.get("path") or ""

    # Dense text block for embedding
    text = f"{filename}\n\nUBS-style:\n{banking}\n\nGeneral:\n{general}"

    # Payload keeps all useful metadata (for filtering and display)
    payload = {
        "source_filename": filename,
        "source_path": path,
        "provider": entry.get("meta", {}).get("provider"),
        "model": entry.get("meta", {}).get("model"),
        "prompt_version": entry.get("meta", {}).get("prompt_version"),
        "length_strategy": entry.get("meta", {}).get("length_strategy"),
        "chunking": entry.get("meta", {}).get("chunking"),
        "banking_lingo": banking,
        "general": general,
        "original_id_sha256": entry["_id"],  # keep original hash for traceability
    }

    # Return original hash as the source string (will be converted to UUID when upserting)
    return text, payload, entry["_id"]


# --------------------------
# Main
# --------------------------
def main():
    log.info("Loading JSON entries...")
    entries = load_entries(BATCH_JSON_PATH)

    # Prepare docs
    texts, payloads, ids = [], [], []
    skipped = 0
    for e in entries:
        try:
            t, p, qid_src = build_text_and_payload(e)
            texts.append(t)
            payloads.append(p)
            ids.append(qid_src)
        except Exception:
            skipped += 1
            continue

    if not texts:
        log.warning("No valid entries to index. Exiting.")
        return

    log.info(f"Prepared {len(texts)} docs (skipped {skipped} errored).")

    # Embedder (HF local only)
    embedder = HFLocalEmbedder(HF_MODEL_NAME)
    vector_size = len(embedder.embed(["probe"])[0])

    # Qdrant client
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY or None, timeout=60.0)

    # Ensure collection exists
    ensure_collection(client, QDRANT_COLLECTION, vector_size)

    # Batch upsert
    total = len(texts)
    n_batches = math.ceil(total / BATCH_SIZE)
    log.info(f"Upserting {total} points to Qdrant in {n_batches} batch(es) (batch={BATCH_SIZE})")

    for i in range(0, total, BATCH_SIZE):
        sl = slice(i, min(i + BATCH_SIZE, total))
        embs = embedder.embed(texts[sl])
        upsert_batch(client, QDRANT_COLLECTION, ids[sl], embs, payloads[sl])
        log.info(f"Upserted {sl.start}-{sl.stop-1}")

    log.info("✅ Done: vectors stored in Qdrant.")


if __name__ == "__main__":
    main()
