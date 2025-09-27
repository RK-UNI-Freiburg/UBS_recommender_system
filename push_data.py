#!/usr/bin/env python3
# import_upsert_with_balance.py
# pip install pandas openpyxl pymongo

import re
import sys
from typing import Optional, Dict, List

import pandas as pd
from pymongo import MongoClient, UpdateOne
from pymongo.errors import BulkWriteError

# ==========================
# HARD-CODED SETTINGS
# ==========================
MONGODB_URI = "mongodb+srv://Rounackk1:Rounackkkkkk@project.d4vgdrx.mongodb.net/?retryWrites=true&w=majority&appName=Project"
DB_NAME = "portfolio_db"
COLLECTION = "porfolio_collection"

# First Excel: portfolio positions (same as before)
EXCEL_FILE = "portfolio.xlsx"                  # <-- set this
SHEET_NAME = "Portfolio Positions"             # or None

REQUIRED_COLS = [
    "Partner ID Fake",
    "Mandate Pricing Name Long",
    "ISIN",
    "Instrument Name Short"
]

# Second Excel: balances
SECOND_EXCEL_FILE = "cash.xlsx"            # <-- set this
SECOND_SHEET_NAME = None                       # or a sheet name if needed
SECOND_REQUIRED_COLS = [
    "Client ID Fake",
    "Balance CHF"
]

# Behavior flags
LOCAL_DROP_DUPLICATES = True
CLEAN_OLD_TWO_FIELD_DOCS = True

# ==========================
# HELPERS
# ==========================
def norm_header(s: str) -> str:
    """Normalize header for tolerant matching (case/space/punct insensitive)."""
    return re.sub(r"[^a-z0-9]", "", str(s).lower())

def normalize_spaces(x) -> Optional[str]:
    """Trim + collapse internal whitespace. Return None for blanks/NaN."""
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return None
    s = str(x)
    s = re.sub(r"\s+", " ", s, flags=re.UNICODE).strip()
    return s or None

def parse_chf(value) -> Optional[float]:
    """Parse 'Balance CHF' into a float; handles CHF labels, commas, apostrophes, spaces."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    s = str(value)
    # remove currency words/symbols
    s = re.sub(r"(chf|fr|sfr|CHF|Fr\.?)", "", s, flags=re.IGNORECASE)
    # remove thousand sep (',' or apostrophe) and spaces
    s = s.replace("'", "").replace(",", "").replace(" ", "")
    # replace european decimal comma if present (already removed above)
    try:
        return float(s) if s not in ("", "-") else None
    except ValueError:
        return None

def read_excel(path: str, sheet_name: Optional[str]) -> pd.DataFrame:
    # If sheet_name is None, load the first sheet instead of a dict
    if sheet_name is None:
        df = pd.read_excel(path, sheet_name=0, engine="openpyxl")
    else:
        df = pd.read_excel(path, sheet_name=sheet_name, engine="openpyxl")
    if df.empty:
        raise ValueError(f"Excel sheet '{sheet_name}' in '{path}' is empty.")
    return df


def pick_required_columns(df: pd.DataFrame, required_cols: List[str]) -> pd.DataFrame:
    norm_map = {norm_header(c): c for c in df.columns}
    chosen = []
    for want in required_cols:
        key = norm_header(want)
        if key not in norm_map:
            raise KeyError(f"Required column missing: '{want}'")
        chosen.append(norm_map[key])
    return df[chosen].copy()

def clean_positions(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = ["partner_id_fake", "mandate_pricing_name_long", "isin", "instrument_name_short"]
    for col in df.columns:
        df[col] = df[col].apply(normalize_spaces)

    before = len(df)
    # Require partner and mandate name
    df = df[~df["partner_id_fake"].isna() & ~df["mandate_pricing_name_long"].isna()].copy()

    if LOCAL_DROP_DUPLICATES:
        df = df.drop_duplicates(
            subset=["partner_id_fake", "mandate_pricing_name_long", "isin", "instrument_name_short"]
        )

    print(f"Positions rows prepared: {len(df)} (from {before})")
    return df

def clean_balances(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = ["client_id_fake", "balance_chf"]
    df["client_id_fake"] = df["client_id_fake"].apply(normalize_spaces)
    df["balance_chf"] = df["balance_chf"].apply(parse_chf)
    # drop rows without client id
    df = df[~df["client_id_fake"].isna()].copy()
    # aggregate duplicates by sum of balances
    agg = df.groupby("client_id_fake", as_index=False)["balance_chf"].sum(min_count=1)
    print(f"Unique clients with balances: {len(agg)}")
    return agg

def to_docs(df: pd.DataFrame) -> List[Dict]:
    return [
        {
            "partner_id_fake": r.partner_id_fake,
            "mandate_pricing_name_long": r.mandate_pricing_name_long,
            "isin": r.isin,
            "instrument_name_short": r.instrument_name_short,
            "balance_chf": (None if pd.isna(r.balance_chf) else float(r.balance_chf))
        }
        for r in df.itertuples(index=False)
    ]

def bulk_upsert(col, docs: List[Dict], batch_size: int = 1000) -> Dict[str, int]:
    total_matched = 0
    total_modified = 0
    total_upserted = 0

    for i in range(0, len(docs), batch_size):
        chunk = docs[i:i+batch_size]
        ops = []
        for d in chunk:
            flt = {
                "partner_id_fake": d["partner_id_fake"],
                "mandate_pricing_name_long": d["mandate_pricing_name_long"],
                "isin": d.get("isin"),
                "instrument_name_short": d.get("instrument_name_short"),
            }
            # Only include balance_chf in $set if present; otherwise leave as-is
            set_doc = {k: v for k, v in d.items()}
            ops.append(UpdateOne(flt, {"$set": set_doc}, upsert=True))

        try:
            res = col.bulk_write(ops, ordered=False)
            total_matched   += res.matched_count
            total_modified  += res.modified_count
            total_upserted  += res.upserted_count
        except BulkWriteError as bwe:
            r = bwe.details
            total_matched   += r.get("nMatched", 0)
            total_modified  += r.get("nModified", 0)
            total_upserted  += r.get("nUpserted", 0)
            err_cnt = len(r.get("writeErrors", []))
            print(f"BulkWriteError on batch {i//batch_size+1}: {err_cnt} errors.")

    return {"matched": total_matched, "modified": total_modified, "upserted": total_upserted}

def cleanup_old_two_field_docs(col) -> int:
    q = { "isin": { "$exists": False }, "instrument_name_short": { "$exists": False } }
    res = col.delete_many(q)
    return res.deleted_count

def ensure_only_partner_index(col):
    try:
        col.drop_indexes()
    except Exception:
        pass
    col.create_index([("partner_id_fake", 1)])
    print("Index ensured: { partner_id_fake: 1 }")

# ==========================
# MAIN
# ==========================
def main():
    # --- Read first Excel (positions) ---
    print("Reading positions Excel…")
    df_pos = read_excel(EXCEL_FILE, SHEET_NAME)
    df_pos = pick_required_columns(df_pos, REQUIRED_COLS)
    df_pos = clean_positions(df_pos)

    if df_pos.empty:
        print("Nothing to import after cleaning positions. Exiting.")
        return

    # --- Read second Excel (balances) ---
    print("Reading balances Excel…")
    df_bal = read_excel(SECOND_EXCEL_FILE, SECOND_SHEET_NAME)
    df_bal = pick_required_columns(df_bal, SECOND_REQUIRED_COLS)
    df_bal = clean_balances(df_bal)

    # --- Join balances to positions on partner/client id ---
    print("Joining balances onto positions…")
    df_joined = df_pos.merge(
        df_bal,
        how="left",
        left_on="partner_id_fake",
        right_on="client_id_fake"
    ).drop(columns=["client_id_fake"], errors="ignore")

    # Ensure column exists even if all NaN
    if "balance_chf" not in df_joined.columns:
        df_joined["balance_chf"] = None

    # --- To docs and upsert ---
    docs = to_docs(df_joined)
    print(f"Docs ready: {len(docs)}")

    print("Connecting to MongoDB Atlas…")
    client = MongoClient(MONGODB_URI)
    col = client[DB_NAME][COLLECTION]

    if CLEAN_OLD_TWO_FIELD_DOCS:
        print("Cleaning old two-field documents…")
        deleted = cleanup_old_two_field_docs(col)
        print(f"Deleted old minimal docs: {deleted}")

    print("Upserting documents (idempotent) with balances…")
    summary = bulk_upsert(col, docs)
    print(f"Upsert summary → matched: {summary['matched']}, "
          f"modified: {summary['modified']}, upserted: {summary['upserted']}")

    print("Creating index on partner_id_fake only…")
    ensure_only_partner_index(col)

    print("Done ✅")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
