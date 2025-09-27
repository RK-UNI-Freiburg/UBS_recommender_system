#!/usr/bin/env python3
"""
Two-phase pipeline (Swisscom Apertus - OpenAI-compatible) with robust JSON & 429 handling:
  Phase 1: Read first N PDFs, create UBS-style + General summaries using a single LLM call per PDF,
           collect all results into one JSON file on disk.
  Phase 2: After ALL summaries are complete, bulk upsert the JSON entries to MongoDB.

Hardening:
- Force strict JSON from the model via response_format={"type":"json_object"}.
- Safe JSON loader removes control characters if needed.
- Per-minute limiter, min spacing, jitter, adaptive slowdown, Retry-After support.

Install:
    pip install openai pymongo PyMuPDF
Run:
    python push_pdf.py
"""

import os
import sys
import time
import json
import re
import random
import hashlib
import logging
from datetime import datetime, timezone
from typing import List, Dict, Any, Tuple, Optional
from collections import deque

import fitz  # PyMuPDF
from pymongo import MongoClient, ASCENDING, UpdateOne
from pymongo import errors as mongo_errors
from openai import OpenAI

# =========================
# HARD-CODED CONFIG
# =========================

# ---- PDFs ----
PDF_FOLDER = r"C:\Users\shouvik\Desktop\Hackathon Zurich\Financial-Peace-of-Mind\data\Research"
MAX_PDFS = 50

# ---- Batch JSON ----
BATCH_JSON_PATH = r"C:\Users\shouvik\Desktop\UBS_Zurich\data\summaries_batch.json"

# ---- MongoDB ----
MONGODB_URI = "mongodb+srv://Rounackk1:Rounackkkkkk@project.d4vgdrx.mongodb.net/?retryWrites=true&w=majority&appName=Project"
MONGODB_DB = "news_summaries_db"
MONGODB_COLLECTION = "news_summaries"

# ---- Apertus (OpenAI-compatible) ----
APERUTUS_API_KEY = "hYSslhErLhFN3M3VdBHnSEkAFAtW"
APERUTUS_BASE_URL = "https://api.swisscom.com/layer/swiss-ai-weeks/apertus-70b/v1"
APERUTUS_MODEL    = "swiss-ai/Apertus-70B"

# ---- LLM & limits ----
TEMPERATURE = 0.2
MAX_TOKENS = 800
MAX_RETRIES = 4
REQUEST_TIMEOUT = 60.0  # seconds

# Prefer ONE call per PDF. Only if text is gigantic, fallback to chunk+reduce:
SINGLE_CALL_CHAR_LIMIT = 200_000
CHUNK_SIZE = 120_000
CHUNK_OVERLAP = 2_000

PROMPT_VERSION = "apertus-v1.3-json"

# ---- Rate limiting ----
RATE_LIMIT_RPM = 8
MIN_CALL_INTERVAL_SEC = 2.5
JITTER_SEC = 0.4
ADAPTIVE_SLOWDOWN_MAX = 12.0

# =========================
# Prompts
# =========================

DUAL_SYSTEM_PROMPT = """You are a strategist at a global investment bank.
Produce two summaries of the same text:
1) UBS-style (institutional tone; sections exactly: Context, Impact, Risks, What to watch; ≤180 words; no advice)
2) General (plain English; one paragraph; ≤140 words)
Return STRICT JSON ONLY with keys:
{
  "banking_lingo": "<UBS-style summary>",
  "general": "<plain-English summary>"
}
No extra text, no markdown, no code fences, no explanations—JSON only."""

REDUCE_SYSTEM_PROMPT = """You are a strategist at a global investment bank.
You will be given multiple chunk-level summaries of one article.
Combine them into TWO outputs in STRICT JSON ONLY with keys:
{"banking_lingo":"...", "general":"..."}
- "banking_lingo": UBS-style; sections: Context, Impact, Risks, What to watch; ≤180 words; no advice.
- "general": plain English; one paragraph; ≤140 words.
No extra text, no markdown, no code fences."""

MAP_SYSTEM_PROMPT = """You are a careful analyst. Summarize the following chunk of a longer article.
Be concise and non-redundant; capture only the chunk's key facts and implications in ≤80 words."""

# =========================
# Logging
# =========================
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("pdf-ingest")

# =========================
# Client + rate limiter
# =========================
_client: Optional[OpenAI] = None
_last_call_time = 0.0
_call_times_window = deque()
_adaptive_slowdown = 0.0

def get_client() -> OpenAI:
    global _client
    if _client is None:
        if not APERUTUS_API_KEY:
            raise RuntimeError("APERUTUS_API_KEY is not set.")
        _client = OpenAI(api_key=APERUTUS_API_KEY, base_url=APERUTUS_BASE_URL)
    return _client

def _decay_adaptive_slowdown():
    global _adaptive_slowdown
    _adaptive_slowdown = max(0.0, _adaptive_slowdown * 0.8)

def _register_429():
    global _adaptive_slowdown
    _adaptive_slowdown = min(ADAPTIVE_SLOWDOWN_MAX, (_adaptive_slowdown or 1.5) * 1.5)

def _enforce_per_minute_limit():
    now = time.time()
    while _call_times_window and now - _call_times_window[0] > 60.0:
        _call_times_window.popleft()
    if len(_call_times_window) >= RATE_LIMIT_RPM:
        sleep_s = 60.0 - (now - _call_times_window[0])
        if sleep_s > 0:
            time.sleep(sleep_s)
        now = time.time()
        while _call_times_window and now - _call_times_window[0] > 60.0:
            _call_times_window.popleft()

def _rate_limit_pause():
    global _last_call_time
    _enforce_per_minute_limit()
    now = time.time()
    dt = now - _last_call_time
    base_wait = max(0.0, MIN_CALL_INTERVAL_SEC - dt)
    wait = base_wait + _adaptive_slowdown + random.uniform(0, JITTER_SEC)
    if wait > 0:
        time.sleep(wait)

def _record_call():
    global _last_call_time
    now = time.time()
    _last_call_time = now
    _call_times_window.append(now)
    _decay_adaptive_slowdown()

# =========================
# Helpers
# =========================
def read_pdf_text(path: str) -> str:
    doc = fitz.open(path)
    blocks: List[str] = []
    for page in doc:
        text = page.get_text("text")
        if text:
            blocks.append(text)
    return "\n".join(blocks).strip()

def normalize_text(s: str) -> str:
    return "\n".join(line.strip() for line in s.splitlines() if line.strip())

def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def chunk_text(s: str, chunk_size: int, overlap: int) -> List[str]:
    if chunk_size <= 0:
        return [s]
    chunks = []
    i, n = 0, len(s)
    while i < n:
        end = min(i + chunk_size, n)
        chunks.append(s[i:end])
        if end == n:
            break
        i = max(0, end - overlap)
    return chunks

# ---------- JSON hardening ----------

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1F\x7F]")

def safe_json_loads(text: str) -> Dict[str, Any]:
    """
    Parse JSON robustly:
      1) Extract the first {...} block if extra text exists.
      2) Try json.loads
      3) On failure, strip control chars and try again.
    """
    text = text.strip()

    # If there are code fences, grab the first {...}
    if text.startswith("```"):
        m = re.search(r"\{.*\}", text, flags=re.S)
        if m:
            text = m.group(0)

    # If the whole output isn't a JSON object, extract first {...}
    if not (text.startswith("{") and text.endswith("}")):
        m = re.search(r"\{.*\}", text, flags=re.S)
        if m:
            text = m.group(0)

    # First attempt
    try:
        return json.loads(text)
    except Exception:
        pass

    # Remove control characters and retry
    cleaned = _CONTROL_CHARS_RE.sub("", text)
    return json.loads(cleaned)

# =========================
# LLM Calls
# =========================
def call_apertus_llm(
    system_prompt: str,
    user_prompt: str,
    *,
    temperature: float,
    max_tokens: int,
    max_retries: int,
    expect_json: bool = False
) -> str:
    client = get_client()
    backoff = 2.0
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            _rate_limit_pause()
            resp = client.chat.completions.create(
                model=APERUTUS_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=float(temperature),
                max_tokens=int(max_tokens),
                # Force JSON when needed:
                response_format={"type": "json_object"} if expect_json else None,
                timeout=REQUEST_TIMEOUT,
            )
            _record_call()
            if resp and getattr(resp, "choices", None) and resp.choices[0].message:
                return (resp.choices[0].message.content or "").strip()
            raise RuntimeError(f"Unexpected Apertus response schema: {resp}")
        except Exception as e:
            last_err = e
            # 429 handling (if status available)
            status = None
            try:
                status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
            except Exception:
                pass
            if status == 429:
                _register_429()
                retry_after = None
                try:
                    response = getattr(e, "response", None)
                    if response and hasattr(response, "headers"):
                        retry_after = response.headers.get("Retry-After")
                except Exception:
                    pass
                sleep_s = float(retry_after) if retry_after else min(backoff, 30.0)
            else:
                sleep_s = min(backoff, 30.0)
            if attempt == max_retries:
                break
            logging.warning(f"Apertus call failed (attempt {attempt}/{max_retries}): {e}. Retrying in {sleep_s:.1f}s...")
            time.sleep(sleep_s)
            backoff *= 1.8
    raise RuntimeError(f"Apertus call failed after {max_retries} attempts. Last error: {last_err}")

# Single-call dual JSON
def summarize_dual_single_call(text: str) -> Dict[str, str]:
    content = call_apertus_llm(
        DUAL_SYSTEM_PROMPT,
        f"Summarize the following article.\n---\n{text}\n---",
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        max_retries=MAX_RETRIES,
        expect_json=True  # <— force JSON on the server side
    )
    js = safe_json_loads(content)
    if not isinstance(js, dict) or "banking_lingo" not in js or "general" not in js:
        raise ValueError("Model did not return required JSON keys.")
    return {"banking_lingo": js["banking_lingo"], "general": js["general"]}

# Fallback chunk+reduce (reduce returns JSON)
def summarize_dual_chunk_reduce(text: str) -> Dict[str, str]:
    chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)
    partials: List[str] = []
    for i, ch in enumerate(chunks, 1):
        part = call_apertus_llm(
            MAP_SYSTEM_PROMPT,
            f"Chunk {i} of {len(chunks)}:\n---\n{ch}\n---",
            temperature=TEMPERATURE,
            max_tokens=300,
            max_retries=MAX_RETRIES,
            expect_json=False  # map emits plain text mini-summaries
        )
        partials.append(part)
    reduce_input = "Combine these chunk summaries into the requested dual outputs as STRICT JSON:\n\n" + \
                   "\n\n".join([f"[Summary {i+1}]\n{p}" for i, p in enumerate(partials)])
    content = call_apertus_llm(
        REDUCE_SYSTEM_PROMPT,
        reduce_input,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        max_retries=MAX_RETRIES,
        expect_json=True  # <— force JSON for reduce
    )
    js = safe_json_loads(content)
    if not isinstance(js, dict) or "banking_lingo" not in js or "general" not in js:
        raise ValueError("Reduce did not return required JSON keys.")
    return {"banking_lingo": js["banking_lingo"], "general": js["general"]}

# =========================
# Phase 1
# =========================
def summarize_all_pdfs_to_json() -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    if not os.path.isdir(PDF_FOLDER):
        raise RuntimeError(f"PDF folder not found: {PDF_FOLDER}")

    all_pdfs = sorted(
        os.path.join(PDF_FOLDER, f) for f in os.listdir(PDF_FOLDER) if f.lower().endswith(".pdf")
    )
    target_pdfs = all_pdfs[:MAX_PDFS]

    if not target_pdfs:
        logger.warning("No PDFs found in the provided folder.")
        results: List[Dict[str, Any]] = []
        write_batch_json(results)
        return results, {"total": 0, "processed": 0, "success": 0, "failed": 0}

    logger.info(f"Found {len(all_pdfs)} PDFs in folder; will process first {len(target_pdfs)}.")
    results: List[Dict[str, Any]] = []
    processed = success = failed = 0
    total_to_do = len(target_pdfs)

    for idx, p in enumerate(target_pdfs, start=1):
        logger.info(f"[{idx}/{total_to_do}] [Summarize] {p}")
        processed += 1
        try:
            text = read_pdf_text(p)
            if not text:
                raise RuntimeError("No extractable text in PDF.")
            text_norm = normalize_text(text)
            file_hash = sha256_text(text_norm)

            if len(text_norm) <= SINGLE_CALL_CHAR_LIMIT:
                duo = summarize_dual_single_call(text_norm)
                length_strategy = "single_call"
                num_chunks = 1
            else:
                duo = summarize_dual_chunk_reduce(text_norm)
                length_strategy = "chunk_reduce"
                num_chunks = len(chunk_text(text_norm, CHUNK_SIZE, CHUNK_OVERLAP))

            stat = os.stat(p)
            entry = {
                "_id": file_hash,
                "source": {
                    "filename": os.path.basename(p),
                    "path": os.path.abspath(p),
                    "filesize_bytes": stat.st_size,
                    "ingested_at": datetime.now(timezone.utc).isoformat()
                },
                "summaries": {
                    "banking_lingo": duo["banking_lingo"],
                    "general": duo["general"]
                },
                "meta": {
                    "provider": "Swisscom Apertus (OpenAI-compatible)",
                    "model": APERUTUS_MODEL,
                    "prompt_version": PROMPT_VERSION,
                    "language": "en",
                    "length_strategy": length_strategy,
                    "chunking": {
                        "chunk_size_chars": CHUNK_SIZE,
                        "overlap_chars": CHUNK_OVERLAP,
                        "num_chunks": num_chunks
                    }
                }
            }
            results.append(entry)
            success += 1

        except Exception as e:
            logger.exception(f"[Summarize] Failed {p}: {e}")
            results.append({
                "_id": None,
                "source": {
                    "filename": os.path.basename(p),
                    "path": os.path.abspath(p)
                },
                "error": f"{type(e).__name__}: {e}"
            })
            failed += 1

    write_batch_json(results)
    logger.info(f"Summarization phase complete. Wrote JSON to: {BATCH_JSON_PATH}")
    logger.info(f"Phase 1 summary: processed={processed}/{total_to_do}, success={success}, failed={failed}")
    return results, {"total": total_to_do, "processed": processed, "success": success, "failed": failed}

def write_batch_json(entries: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(BATCH_JSON_PATH), exist_ok=True)
    with open(BATCH_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)

# =========================
# Phase 2
# =========================
def push_json_to_mongo(entries: List[Dict[str, Any]]) -> int:
    client = MongoClient(MONGODB_URI, retryWrites=True)
    db = client[MONGODB_DB]
    coll = db[MONGODB_COLLECTION]

    try:
        coll.create_index([("source.filename", ASCENDING)], name="idx_source_filename", unique=False)
    except Exception as e:
        logger.warning(f"Index creation warning (ignored): {e}")

    ops: List[UpdateOne] = []
    skipped_errors = 0
    for doc in entries:
        if doc.get("error") or not doc.get("_id"):
            skipped_errors += 1
            continue
        ops.append(UpdateOne({"_id": doc["_id"]}, {"$set": doc}, upsert=True))

    if not ops:
        logger.warning("No valid entries to upsert (all failed or empty). Skipping DB write.")
        logger.info(f"Phase 2 summary: upserted=0, skipped_due_to_errors={skipped_errors}")
        return 0

    logger.info(f"Pushing {len(ops)} documents to MongoDB (skipped {skipped_errors} errored files).")
    try:
        res = coll.bulk_write(ops, ordered=False)
        upserted = len(res.upserted_ids)
        logger.info(
            f"MongoDB upsert complete. matched={res.matched_count}, upserted={upserted}, modified={res.modified_count}"
        )
        logger.info(f"Phase 2 summary: upserted={upserted}, skipped_due_to_errors={skipped_errors}")
        return upserted
    except mongo_errors.BulkWriteError as bwe:
        logger.exception(f"Bulk write error: {bwe.details}")
        raise

# =========================
# Main
# =========================
def main():
    try:
        entries, counters = summarize_all_pdfs_to_json()   # Phase 1
        upserted = push_json_to_mongo(entries)             # Phase 2
        logger.info(
            f"All done. PDFs processed={counters.get('processed',0)} "
            f"(success={counters.get('success',0)}, failed={counters.get('failed',0)}), "
            f"Mongo upserted={upserted}."
        )
    except mongo_errors.PyMongoError as me:
        logger.exception(f"MongoDB error: {me}")
        sys.exit(2)
    except Exception as e:
        logger.exception(f"Fatal error: {e}")
        sys.exit(3)

if __name__ == "__main__":
    main()
