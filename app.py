# app.py
import hashlib
from typing import Dict, Any, List, Tuple

import streamlit as st
import streamlit.components.v1 as components

from reposne import analyze_news_for_partner, fetch_partner_holdings

# ──────────────────────────────────────────────────────────────────────────────
# Page setup
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="UBS Recommendation System", page_icon="🏦", layout="wide")

st.title("🏦 UBS Recommendation System")
st.markdown('<div style="height:8px;background:#e5e7eb22;border-radius:4px;margin:6px 0 18px 0;"></div>', unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────
AVATAR_EMOJIS = ["🦊","🦁","🐻","🐯","🦉","🦄","🐼","🐨","🐸","🐙","🐧","🐳"]
ARROW = {
    "BUY/ADD":"🟢⬆️","BUY":"🟢⬆️",
    "SELL":"🔴⬇️","REDUCE":"🔴⬇️","REDUCE/TRIM":"🔴⬇️","TRIM":"🔴⬇️",
    "HOLD":"🟡➡️","WATCHLIST":"🔵👁️",
}

BUY_SET   = {"BUY/ADD", "BUY"}
SELL_SET  = {"SELL", "REDUCE", "REDUCE/TRIM", "TRIM"}

def norm(s: str) -> str:
    return (s or "").strip().lower()

def pick_avatar(name: str) -> str:
    h = int(hashlib.md5((name or "x").encode("utf-8")).hexdigest(), 16)
    return AVATAR_EMOJIS[h % len(AVATAR_EMOJIS)]

def default_hold() -> Dict[str, Any]:
    return {
        "action":"HOLD",
        "confidence":0.5,
        "rationale":"No material impact detected from current news context.",
        "risk_flags":[],
        "news_refs":[],
        "expected_horizon":"mid"
    }

def index_by_name(recs: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    m = {}
    for r in recs or []:
        k = norm(r.get("instrument_name_short"))
        if k:
            m[k] = r
    return m

def ring_color(action: str) -> str:
    a = (action or "").upper()
    return {
        "BUY/ADD":"#10B981","BUY":"#10B981",
        "SELL":"#EF4444","REDUCE":"#EF4444","REDUCE/TRIM":"#EF4444","TRIM":"#EF4444",
        "HOLD":"#F59E0B","WATCHLIST":"#3B82F6",
    }.get(a, "#6B7280")

def is_impacted(action: str) -> bool:
    a = (action or "").upper()
    return (a in BUY_SET) or (a in SELL_SET)

# Fully inline-styled card (inside iframe) so dark mode text is always readable
def render_card_html(name: str, itype: str, meta_items: List[str], action: str) -> str:
    emoji = pick_avatar(name)
    ring = ring_color(action)
    arrow = ARROW.get((action or "").upper(), "⚪️➖")
    meta_html = "".join(
        f'<span style="background:#111827;border:1px solid #374151;padding:2px 6px;border-radius:999px;">{m}</span>'
        for m in meta_items if m
    )
    safe_name = name or "UNKNOWN"
    safe_itype = itype or "—"
    return f"""
      <div style="border:1px solid #374151;border-radius:14px;padding:10px 12px;background:#1f2937;">
        <div style="display:flex;align-items:center;gap:10px;">
          <div style="position:relative;width:28px;height:28px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:18px;background:#f3f4f6;">
            {emoji}
            <div style="position:absolute;inset:-3px;border-radius:50%;border:2px solid {ring};"></div>
          </div>
          <div style="flex:1;">
            <div style="font-weight:800;color:#ffffff;line-height:1.15;font-size:16px;letter-spacing:.1px;">{safe_name}</div>
            <div style="color:#9ca3af;font-size:12px;">{safe_itype}</div>
          </div>
          <div style="font-size:18px;">{arrow}</div>
        </div>
        <div style="margin-top:8px;display:flex;gap:8px;flex-wrap:wrap;font-size:11px;color:#e5e7eb;">
          {meta_html}
        </div>
      </div>
    """

# ──────────────────────────────────────────────────────────────────────────────
# Sidebar inputs
# ──────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("🔎 Analyze News Impact")
    partner_id = st.text_input("Partner ID Fake", value="1k8hoDJI0z")
    news_query = st.text_area(
        "News (paste headline/summary)",
        height=120,
        value="Trump announces 300 million dollar investment in insurances"
    )
    run_btn = st.button("Run Analysis", use_container_width=True)

if not run_btn:
    st.info("Enter a news headline/summary and a Partner ID, then click **Run Analysis**.")
    st.stop()

# ──────────────────────────────────────────────────────────────────────────────
# Backend calls
# ──────────────────────────────────────────────────────────────────────────────
holdings: List[Dict[str, Any]] = fetch_partner_holdings(partner_id)
recs: List[Dict[str, Any]] = analyze_news_for_partner(news_query, partner_id)
rec_map: Dict[str, Dict[str, Any]] = index_by_name(recs)

# Build (holding, rec) list and filter to impacted if any
def build_pairs(hh: List[Dict[str, Any]], rm: Dict[str, Dict[str, Any]]) -> Tuple[List[Tuple[Dict[str, Any], Dict[str, Any]]], List[Tuple[Dict[str, Any], Dict[str, Any]]]]:
    all_pairs, impacted = [], []
    for h in hh:
        name = h.get("instrument_name_short") or "UNKNOWN"
        r = rm.get(norm(name), default_hold())
        pair = (h, r)
        all_pairs.append(pair)
        if is_impacted(r.get("action")):
            impacted.append(pair)
    return all_pairs, impacted

all_pairs, impacted_pairs = build_pairs(holdings, rec_map)
use_impacted = len(impacted_pairs) > 0
cards_source = impacted_pairs if use_impacted else all_pairs

# Names list for the details panel
def name_from_pair(p: Tuple[Dict[str, Any], Dict[str, Any]]) -> str:
    return p[0].get("instrument_name_short") or "UNKNOWN"

names_for_panel = [name_from_pair(p) for p in cards_source]

# ──────────────────────────────────────────────────────────────────────────────
# Layout
# ──────────────────────────────────────────────────────────────────────────────
left, right = st.columns([1.3, 1])

# Left: holdings grid (impacted only if any; else all)
with left:
    if use_impacted:
        st.subheader(f"Impacted Holdings · {len(cards_source)} instruments")
        st.caption("Showing only BUY/ADD and SELL/REDUCE/TRIM.")
    else:
        st.subheader(f"Client Holdings · {len(holdings)} instruments")
        st.caption("Under UBS Advise/Advice mandate")

    if not cards_source:
        st.info("No impacted holdings for this news.")
    else:
        cols = st.columns(4)  # 4 across for tighter cards
        for i, (h, r) in enumerate(cards_source):
            name = h.get("instrument_name_short") or "UNKNOWN"
            itype = h.get("instrument_type") or h.get("asset_class") or "—"

            meta_items = []
            if h.get("quantity") is not None:
                meta_items.append(f"qty: {h.get('quantity')}")
            if h.get("market_value") is not None:
                mv = h.get("market_value")
                ccy = h.get("currency") or ""
                meta_items.append(f"mv: {mv} {ccy}".strip())
            if (h.get("ticker") or h.get("isin")):
                meta_items.append(f"id: {h.get('ticker') or h.get('isin')}")

            html = render_card_html(name, itype, meta_items, r.get("action"))
            with cols[i % 4]:
                components.html(html, height=118, scrolling=False)

# Right: decision details (sync with same source list)
with right:
    st.subheader("Decision Details")
    if not names_for_panel:
        st.info("Nothing to show.")
    else:
        # Default selection: first item (already impacted-first if any)
        sel_name = st.selectbox("Choose instrument", options=names_for_panel, index=0)
        # Find selected pair
        sel_pair = None
        for p in cards_source:
            if name_from_pair(p) == sel_name:
                sel_pair = p
                break
        _, sel_rec = sel_pair if sel_pair else (None, default_hold())

        st.markdown(
            f"""
            <div style="border:1px solid #374151;border-radius:14px;padding:14px;background:#111827;">
              <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">
                <div style="width:10px;height:10px;border-radius:50%;background:transparent;border:2px solid #ffffff33;"></div>
                <div style="font-weight:800;color:#ffffff;line-height:1.15;font-size:16px;letter-spacing:.1px;">{sel_name}</div>
                <div style="margin-left:auto;font-size:18px;">{ARROW.get((sel_rec.get('action','') or '').upper(),'⚪️➖')}</div>
              </div>
              <div style="color:#e5e7eb;font-size:13px;"><b style="color:#ffffff;">Action:</b> {sel_rec.get("action","HOLD")}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.caption("Confidence")
        conf = max(0.0, min(1.0, float(sel_rec.get("confidence") or 0)))
        st.progress(conf)

        st.caption("Rationale")
        st.write(sel_rec.get("rationale") or "—")

        st.caption("Risk flags")
        flags = sel_rec.get("risk_flags") or []
        if flags:
            chips = " ".join(
                [f"""<span style="display:inline-block;background:#111827;color:#e5e7eb;
                     padding:4px 8px;border-radius:999px;font-size:12px;border:1px solid #374151;
                     margin-right:6px;margin-bottom:6px;">{f}</span>""" for f in flags]
            )
            st.markdown(chips, unsafe_allow_html=True)
        else:
            st.write("—")
