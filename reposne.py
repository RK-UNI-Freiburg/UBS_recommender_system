"""
News → Hybrid Search (Qdrant + Mongo) → UBS Advise/Advice Holdings → Apertus LLM
Hard-coded config (no .env). OpenAI-compatible call with robust endpoint handling.
"""

import json
import logging
import re
from typing import List, Dict, Any, Optional

import requests
from pymongo import MongoClient

# Import your hybrid search + context builder
from hybridsearch import (
    hybrid_search,
    compile_news_context,
    MONGODB_URI as NEWS_MONGO_URI,
    MONGODB_DB as NEWS_DB,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("news-action-advisor")

# ───────────────────────────────────────────────────────────────────────────────
# HARD-CODED CONFIG (replace placeholders with your real values)
# ───────────────────────────────────────────────────────────────────────────────

# Mongo (reuse same cluster)
MONGODB_URI_HOLDINGS = "mongodb+srv://Rounackk1:Rounackkkkkk@project.d4vgdrx.mongodb.net/?retryWrites=true&w=majority&appName=Project"
HOLDINGS_DB          = "portfolio_db"          # <- keep as you set; change if needed
HOLDINGS_COLL        = "porfolio_collection"   # <- if it's actually "portfolio_collection", fix here

# LLM (Apertus - OpenAI compatible). NOTE: This BASE already ends with /v1
APERTUS_API_BASE     = "https://api.swisscom.com/layer/swiss-ai-weeks/apertus-70b/v1"
APERTUS_API_KEY      = "hYSslhErLhFN3M3VdBHnSEkAFAtW"
APERTUS_MODEL        = "swiss-ai/Apertus-70B"

# How much to send
MAX_NEWS_ITEMS       = 6
MAX_NEWS_CHARS       = 900
MAX_HOLDINGS         = 100

# ───────────────────────────────────────────────────────────────────────────────
# Mongo helpers
# ───────────────────────────────────────────────────────────────────────────────
def _mongo_client() -> MongoClient:
    if not MONGODB_URI_HOLDINGS:
        raise RuntimeError("MONGODB_URI_HOLDINGS is empty.")
    return MongoClient(MONGODB_URI_HOLDINGS)

def fetch_partner_holdings(partner_id_fake: str, limit: int = MAX_HOLDINGS) -> List[Dict[str, Any]]:
    """
    Returns holdings under UBS Advise/Advice for a partner.
    Accepts both spellings (Advise/Advice), case-insensitive.
    """
    mc = _mongo_client()
    coll = mc[HOLDINGS_DB][HOLDINGS_COLL]

    regex = re.compile(r"UBS\s*Advice", flags=re.IGNORECASE)
    cursor = coll.find(
        {
            "partner_id_fake": partner_id_fake,
            "mandate_pricing_name_long": {"$regex": regex},
        },
        {
            "_id": 0,
            "partner_id_fake": 1,
            "mandate_pricing_name_long": 1,
            "instrument_name_short": 1,
            "instrument_type": 1,
            "asset_class": 1,
            "ticker": 1,
            "isin": 1,
            "market_value": 1,
            "quantity": 1,
            "currency": 1,
        },
    ).limit(limit)

    holdings = list(cursor)
    if not holdings:
        log.warning("No UBS Advise/Advice holdings found for this partner_id_fake. Check DB/COLL/field names.")
    return holdings

# ───────────────────────────────────────────────────────────────────────────────
# Prompt building
# ───────────────────────────────────────────────────────────────────────────────
def compile_holdings_context(holdings: List[Dict[str, Any]], max_items: int = MAX_HOLDINGS) -> str:
    lines = []
    for h in holdings[:max_items]:
        name = h.get("instrument_name_short") or "UNKNOWN"
        itype = h.get("instrument_type") or h.get("asset_class") or "unspecified"
        ticker = h.get("ticker") or h.get("isin") or ""
        mv = h.get("market_value")
        qty = h.get("quantity")
        ccy = h.get("currency") or ""
        meta = []
        if ticker: meta.append(f"id:{ticker}")
        if mv is not None: meta.append(f"mv:{mv}")
        if qty is not None: meta.append(f"qty:{qty}")
        if ccy: meta.append(f"ccy:{ccy}")
        meta_str = (" | " + " ".join(meta)) if meta else ""
        lines.append(f"- {name} ({itype}){meta_str}")
    return "\n".join(lines)

def build_llm_messages(news_query: str, news_ctx: str, holdings_ctx: str) -> List[Dict[str, str]]:
    system = (
        "You are a portfolio assistant for UBS internal advisory. "
        "Given (A) the latest news context and (B) a client's holdings under the UBS Advice mandate, "
        "produce clear, actionable guidance for each instrument. "
        "Actions must be one of: BUY/ADD, HOLD, REDUCE/TRIM, SELL, or WATCHLIST. "
        "Tie each action to specific news items by their bracketed index (e.g., [1], [3]). "
        "If the news is insufficient or irrelevant, return HOLD with rationale 'No material impact'. "
        "Be concise and professional. Do not include disclaimers."
    )
    user = f"""
# NEWS QUERY
{news_query}

# NEWS CONTEXT (ranked, fused from dense + keyword)
{news_ctx or 'No relevant news items were found.'}

# CLIENT HOLDINGS (instrument_name_short with optional fields)
{holdings_ctx}

# REQUIRED OUTPUT (STRICT JSON):
[
  {{
    "instrument_name_short": "<string>",
    "action": "BUY/ADD|HOLD|REDUCE/TRIM|SELL|WATCHLIST",
    "confidence": <float 0..1>,
    "rationale": "<<=300 chars, 1-2 sentences>",
    "news_refs": [<integers referencing the [n] lines in NEWS CONTEXT>],
    "expected_horizon": "short|mid|long",
    "risk_flags": ["<strings>"]
  }},
  ...
]

Return only JSON. No preamble or explanations.
""".strip()
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

# ───────────────────────────────────────────────────────────────────────────────
# LLM caller (OpenAI-compatible) with robust endpoints & fallback
# ───────────────────────────────────────────────────────────────────────────────
def _candidate_urls(base: str) -> List[str]:
    """
    Build candidate OpenAI-style endpoints depending on whether base already ends with /v1.
    Tries `/chat/completions`, then `/completions`, then `/responses`.
    """
    b = base.rstrip("/")
    suffixes = ["/chat/completions", "/completions", "/responses"]
    urls = []
    if b.endswith("/v1"):
        for s in suffixes:
            urls.append(b + s)
    else:
        for s in suffixes:
            urls.append(b + "/v1" + s)
    return urls

def call_apertus_llm(messages: List[Dict[str, str]],
                     model: Optional[str] = None,
                     temperature: float = 0.2,
                     timeout: int = 60) -> str:
    base = APERTUS_API_BASE
    key = APERTUS_API_KEY
    mdl = model or APERTUS_MODEL

    if not base or not key:
        raise RuntimeError("APERTUS_API_BASE or APERTUS_API_KEY not set (hard-coded constants at top).")

    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        # Some gateways also accept an API key header—harmless to include:
        "x-api-key": key,
    }
    payload = {
        "model": mdl,
        "messages": messages,
        "temperature": temperature,
        "response_format": {"type": "json_object"},
    }

    last_err = None
    for url in _candidate_urls(base):
        # Try with response_format
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if resp.status_code < 400:
                data = resp.json()
                return data["choices"][0]["message"]["content"]
            # If endpoint rejects response_format, retry without it
            txt = resp.text or ""
            if ("response_format" in txt.lower()) or (resp.status_code in (400, 404)):
                p2 = dict(payload)
                p2.pop("response_format", None)
                resp2 = requests.post(url, headers=headers, json=p2, timeout=timeout)
                if resp2.status_code < 400:
                    data = resp2.json()
                    return data["choices"][0]["message"]["content"]
                last_err = RuntimeError(f"LLM HTTP {resp2.status_code} at {url}: {resp2.text}")
            else:
                last_err = RuntimeError(f"LLM HTTP {resp.status_code} at {url}: {txt}")
        except Exception as e:
            last_err = e
        # try next candidate url

    if last_err:
        raise last_err
    raise RuntimeError("LLM call failed for all candidate endpoints.")

# ───────────────────────────────────────────────────────────────────────────────
# Main flow
# ───────────────────────────────────────────────────────────────────────────────
def analyze_news_for_partner(news_query: str, partner_id_fake: str) -> List[Dict[str, Any]]:
    """
    1) hybrid_search(news_query)
    2) fetch UBS Advise/Advice holdings for partner_id_fake
    3) build prompt and call Apertus LLM
    4) parse and return JSON list of actions
    """
    hits = hybrid_search(news_query)
    news_ctx = compile_news_context(hits, max_items=MAX_NEWS_ITEMS, max_chars=MAX_NEWS_CHARS)

    holdings = fetch_partner_holdings(partner_id_fake)
    holdings_ctx = compile_holdings_context(holdings, max_items=MAX_HOLDINGS)

    if not holdings:
        return []

    messages = build_llm_messages(news_query, news_ctx, holdings_ctx)
    llm_raw = call_apertus_llm(messages)

    try:
        parsed = json.loads(llm_raw)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict):
            for key in ("results", "actions", "data", "recommendations"):
                if key in parsed and isinstance(parsed[key], list):
                    return parsed[key]
            return [parsed]
        raise ValueError("LLM returned unexpected JSON structure.")
    except Exception as e:
        raise RuntimeError(f"Failed to parse LLM JSON: {e}\nRaw content:\n{llm_raw}")

# ───────────────────────────────────────────────────────────────────────────────
# CLI demo
# ───────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demo_news = "Paccar is a big winner of Trump’s tariff on heavy trucks, but so are some non-U.S. companies"
    demo_partner = "1k8hoDJI0z"  # replace with your partner_id_fake
    actions = analyze_news_for_partner(demo_news, demo_partner)
    print(json.dumps(actions, indent=2, ensure_ascii=False))
