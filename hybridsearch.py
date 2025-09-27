#!/usr/bin/env python3
"""
Hybrid search with RRF over Qdrant (dense) + MongoDB (keyword).

- Embeds query using the same SentenceTransformer model used for indexing
- Qdrant vector search -> ranked list A
- MongoDB text search   -> ranked list B
- RRF fuse -> final list

Assumptions:
- Qdrant payload contains "original_id_sha256" for mapping back to Mongo _id
- MongoDB collection has a text index over summaries fields (created below if missing)

Adds: compile_news_context() helper to create a compact LLM-friendly summary.
"""

import logging
from typing import List, Dict, Any, Tuple
import uuid
from textwrap import shorten

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels  # noqa: F401  (kept for future filters)
from pymongo import MongoClient
from pymongo.errors import OperationFailure

# --------------------------
# HARD-CODED CONFIG
# --------------------------
# Qdrant
QDRANT_URL         = "https://3fe64dad-b527-4818-aadc-d9dd1ab1f0e3.eu-central-1-0.aws.cloud.qdrant.io:6333"
QDRANT_API_KEY     = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.7msWbYBHWgXDz7iZfxAu1b-x1u3FwHYmCJCRM4mtCkk"
QDRANT_COLLECTION  = "news_summaries_vec"

# MongoDB
MONGODB_URI        = "mongodb+srv://Rounackk1:Rounackkkkkk@project.d4vgdrx.mongodb.net/?retryWrites=true&w=majority&appName=Project"
MONGODB_DB         = "news_summaries_db"
MONGODB_COLL       = "news_summaries"

# Embedding model (must match indexing time)
HF_MODEL_NAME      = "sentence-transformers/all-MiniLM-L6-v2"

# Search params
TOPK_QDRANT        = 20
TOPK_MONGO         = 20
RRF_K              = 60     # standard ~60
FINAL_K            = 10     # how many to return

# LLM-context formatting defaults (used by compile_news_context)
MAX_NEWS_ITEMS     = 6
MAX_NEWS_CHARS     = 900

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("hybrid-rrf")


# --------------------------
# Utilities
# --------------------------
def to_qdrant_uuid(s: str) -> str:
    try:
        return str(uuid.UUID(s))
    except Exception:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, s))


def ensure_mongo_text_index(coll) -> None:
    """
    Ensure a single text index exists on the key fields we search.
    MongoDB allows only ONE text index per collection.
    """
    try:
        # If already exists, this is a no-op (same spec/name -> OK)
        coll.create_index(
            [
                ("summaries.banking_lingo", "text"),
                ("summaries.general", "text"),
                ("source.filename", "text"),
            ],
            name="text_idx_summaries",
            default_language="english",
        )
    except OperationFailure as e:
        # Ignore if an incompatible text index already exists. You can drop/recreate manually if needed.
        log.warning(f"Text index create warning (ignored): {e}")


def rrf_fuse(ranklist_a: List[str], ranklist_b: List[str], k: int = 60) -> Dict[str, float]:
    """
    Reciprocal Rank Fusion: score(d) = sum(1 / (k + rank_d_in_list))
    rank is 1-based. If doc not present in a list, it contributes 0 from that list.
    """
    scores: Dict[str, float] = {}
    for i, docid in enumerate(ranklist_a, start=1):
        scores[docid] = scores.get(docid, 0.0) + 1.0 / (k + i)
    for j, docid in enumerate(ranklist_b, start=1):
        scores[docid] = scores.get(docid, 0.0) + 1.0 / (k + j)
    return scores


# --------------------------
# Core search functions
# --------------------------
def qdrant_dense_search(client: QdrantClient, query_emb: List[float], topk: int) -> List[Tuple[str, float, Dict[str, Any]]]:
    """
    Returns list of (mongo_id_sha256, score, payload)
    """
    res = client.search(
        collection_name=QDRANT_COLLECTION,
        query_vector=query_emb,
        limit=topk,
        with_payload=True,
        with_vectors=False,
        score_threshold=None,
    )
    out = []
    for p in res:
        payload = p.payload or {}
        mongo_id = payload.get("original_id_sha256")
        if not mongo_id:
            # Fallback: if not present, we can't map back—skip
            continue
        out.append((mongo_id, float(p.score), payload))
    return out


def mongo_keyword_search(coll, query: str, topk: int) -> List[Tuple[str, float, Dict[str, Any]]]:
    """
    Returns list of (mongo_id_sha256, text_score, doc)
    Uses $text search; requires a text index.
    """
    ensure_mongo_text_index(coll)
    cursor = coll.find(
        {"$text": {"$search": query}},
        {
            "score": {"$meta": "textScore"},
            "source.filename": 1,
            "summaries.general": 1,
            "summaries.banking_lingo": 1,
            "meta": 1,
        },
    ).sort([("score", {"$meta": "textScore"})]).limit(topk)

    out = []
    for doc in cursor:
        mid = doc.get("_id")
        score = float(doc.get("score", 0.0))
        out.append((str(mid), score, doc))
    return out


def embed_query(model: SentenceTransformer, query: str) -> List[float]:
    v = model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
    return v.tolist()


# --------------------------
# Hybrid search
# --------------------------
def hybrid_search(query: str) -> List[Dict[str, Any]]:
    # Load embedder
    model = SentenceTransformer(HF_MODEL_NAME)

    # Embed query
    q_emb = embed_query(model, query)

    # Qdrant client
    qclient = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY or None, timeout=60.0)

    # Mongo client
    mclient = MongoClient(MONGODB_URI)
    coll = mclient[MONGODB_DB][MONGODB_COLL]

    # Run both searches
    dense = qdrant_dense_search(qclient, q_emb, TOPK_QDRANT)           # (id, score, payload)
    kw    = mongo_keyword_search(coll, query, TOPK_MONGO)              # (id, score, doc)

    # Build rank lists (ordered ids)
    dense_ids = [docid for docid, _, _ in dense]
    kw_ids    = [docid for docid, _, _ in kw]

    # RRF fusion
    fused_scores = rrf_fuse(dense_ids, kw_ids, k=RRF_K)
    # Sort by fused score desc, then slice FINAL_K
    ranked_ids = sorted(fused_scores.keys(), key=lambda x: fused_scores[x], reverse=True)[:FINAL_K]

    # Build a quick lookup to fetch/display docs
    kw_map   = {docid: (score, doc) for docid, score, doc in kw}
    dense_map= {docid: (score, payload) for docid, score, payload in dense}

    results: List[Dict[str, Any]] = []
    for rank, docid in enumerate(ranked_ids, start=1):
        # Prefer Mongo doc for display; fallback to Qdrant payload
        m_hit = kw_map.get(docid)
        d_hit = dense_map.get(docid)

        filename = None
        general  = None
        banking  = None

        if m_hit:
            _, mdoc = m_hit
            filename = (mdoc.get("source") or {}).get("filename")
            sums = mdoc.get("summaries") or {}
            general = sums.get("general")
            banking = sums.get("banking_lingo")
        elif d_hit:
            payload = d_hit[1]
            filename = payload.get("source_filename")
            general  = payload.get("general")
            banking  = payload.get("banking_lingo")

        results.append({
            "rank": rank,
            "doc_id": docid,
            "fused_score": fused_scores[docid],
            "dense_score": d_hit[0] if d_hit else None,
            "text_score": m_hit[0] if m_hit else None,
            "filename": filename,
            "general": general,
            "banking_lingo": banking,
        })

    return results


# --------------------------
# Helper for LLM prompting
# --------------------------
def compile_news_context(hits: List[Dict[str, Any]],
                         max_items: int = MAX_NEWS_ITEMS,
                         max_chars: int = MAX_NEWS_CHARS) -> str:
    """
    Converts hybrid_search results to a compact, enumerated context for the LLM.
    Each line starts with [n] to enable explicit citation by the model.
    """
    lines = []
    for i, h in enumerate(hits[:max_items], start=1):
        gen = (h.get("general") or "").strip()
        bank = (h.get("banking_lingo") or "").strip()
        summary = bank or gen or ""
        summary = shorten(summary.replace("\n", " "), width=max_chars, placeholder="…")
        src = h.get("filename") or "unknown_source"
        fused = h.get("fused_score", 0.0)
        lines.append(f"[{i}] source={src} | fused={fused:.4f} :: {summary}")
    return "\n".join(lines)


# --------------------------
# Demo run
# --------------------------
if __name__ == "__main__":
    sample_query = "Paccar is a big winner of Trump’s tariff on heavy trucks, but so are some non-U.S. companies"
    log.info(f"Running hybrid search for: {sample_query}")
    hits = hybrid_search(sample_query)

    # Pretty print
    for h in hits:
        print("="*80)
        print(f"Rank: {h['rank']} | Fused: {h['fused_score']:.6f} "
              f"| Dense: {h['dense_score'] if h['dense_score'] is None else round(h['dense_score'],6)} "
              f"| Text:  {h['text_score'] if h['text_score'] is None else round(h['text_score'],6)}")
        print(f"ID: {h['doc_id']}")
        print(f"File: {h.get('filename')}")
        print("\nGeneral:")
        print((h.get('general') or "")[:600])
        print("\nUBS-style:")
        print((h.get('banking_lingo') or "")[:600])

    print("\n--- LLM Context Preview ---")
    print(compile_news_context(hits))
