"""
data_utils.py
Handles data loading (CSV, Excel, JSON, SQLite, SQL), data profiling,
and semantic column mapping so analytics modules work on any dataset.
"""

import io
import re
import sqlite3
import pandas as pd
import numpy as np
from sqlalchemy import create_engine, text


# ---------------------------------------------------------------------------
# LOADERS
# ---------------------------------------------------------------------------

def load_csv(file) -> pd.DataFrame:
    return pd.read_csv(file)


def load_excel(file, sheet_name=0) -> pd.DataFrame:
    return pd.read_excel(file, sheet_name=sheet_name)


def load_json(file) -> pd.DataFrame:
    return pd.read_json(file)


def load_sqlite(file, table_name=None):
    """Load a table from an uploaded SQLite file. Returns (df, list_of_tables)."""
    tmp_path = "/tmp/_uploaded_studio.db"
    with open(tmp_path, "wb") as f:
        f.write(file.getbuffer())
    conn = sqlite3.connect(tmp_path)
    tables = pd.read_sql("SELECT name FROM sqlite_master WHERE type='table';", conn)["name"].tolist()
    if table_name is None and tables:
        table_name = tables[0]
    df = pd.read_sql(f"SELECT * FROM {table_name}", conn) if table_name else pd.DataFrame()
    conn.close()
    return df, tables


def load_from_sql_connection(conn_string: str, query: str) -> pd.DataFrame:
    engine = create_engine(conn_string)
    with engine.connect() as conn:
        return pd.read_sql(text(query), conn)


def get_excel_sheets(file) -> list:
    xls = pd.ExcelFile(file)
    return xls.sheet_names


# ---------------------------------------------------------------------------
# SEMANTIC COLUMN MAPPING
# ---------------------------------------------------------------------------

SEMANTIC_KEYWORDS = {
    "date": ["date", "order_date", "transaction_date", "created_at", "timestamp", "invoice_date", "time"],
    "revenue": ["revenue", "sales", "amount", "total", "price", "net_sales", "gross_sales", "total_amount"],
    "quantity": ["qty", "quantity", "units", "units_sold", "count"],
    "customer_id": ["customer_id", "cust_id", "client_id", "customer", "user_id", "buyer_id"],
    "product_id": ["product_id", "sku", "item_id", "product", "item"],
    "product_name": ["product_name", "item_name", "product_title", "description"],
    "category": ["category", "product_category", "segment", "department"],
    "cost": ["cost", "cogs", "unit_cost", "purchase_price"],
    "profit": ["profit", "margin", "net_profit", "gross_profit"],
    "region": ["region", "state", "country", "city", "location"],
    "order_id": ["order_id", "invoice_id", "transaction_id", "order_no"],
}


# Roles that must resolve to a NUMERIC column. Used to prevent text columns
# (e.g. "country") from being fuzzy-matched into a role like "quantity" via a
# stray substring (e.g. "count" inside "country").
NUMERIC_ROLES = {"revenue", "quantity", "cost", "profit"}


def infer_semantic_roles(df: pd.DataFrame) -> dict:
    """
    Map dataframe columns to business roles (revenue, date, customer_id, etc.)
    using fuzzy keyword matching + dtype checks. Returns {role: column_name or None}.
    """
    roles = {role: None for role in SEMANTIC_KEYWORDS}
    lower_cols = {c: c.lower().strip().replace(" ", "_") for c in df.columns}
    numeric_cols = set(df.select_dtypes(include=np.number).columns)

    for role, keywords in SEMANTIC_KEYWORDS.items():
        candidates = numeric_cols if role in NUMERIC_ROLES else set(df.columns)
        best_match = None

        # Pass 1: exact match against the normalized column name
        for col, lc in lower_cols.items():
            if col not in candidates:
                continue
            if any(kw == lc for kw in keywords):
                best_match = col
                break

        # Pass 2: whole-word match only (word boundaries), never a raw substring —
        # this is what previously let "count" match inside "country".
        if best_match is None:
            for col, lc in lower_cols.items():
                if col not in candidates:
                    continue
                if any(re.search(rf"(^|_){re.escape(kw)}($|_)", lc) for kw in keywords):
                    best_match = col
                    break

        roles[role] = best_match

    # dtype-based fallback for date
    if roles["date"] is None:
        for col in df.columns:
            if np.issubdtype(df[col].dtype, np.datetime64):
                roles["date"] = col
                break

    # dtype-based fallback for revenue (largest-magnitude numeric column)
    if roles["revenue"] is None:
        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        if numeric_cols:
            means = {c: df[c].abs().mean() for c in numeric_cols}
            roles["revenue"] = max(means, key=means.get)

    return roles


def try_parse_dates(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    df = df.copy()
    if date_col and date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    return df


# ---------------------------------------------------------------------------
# PROFILING
# ---------------------------------------------------------------------------

def profile_dataframe(df: pd.DataFrame) -> dict:
    n_rows, n_cols = df.shape
    missing = df.isna().sum()
    missing_pct = (missing / max(n_rows, 1) * 100).round(2)
    dup_count = df.duplicated().sum()

    numeric_df = df.select_dtypes(include=np.number)
    stats = numeric_df.describe().T if not numeric_df.empty else pd.DataFrame()

    corr = numeric_df.corr(numeric_only=True) if numeric_df.shape[1] > 1 else pd.DataFrame()

    dtypes = df.dtypes.astype(str)

    col_summary = pd.DataFrame({
        "dtype": dtypes,
        "missing": missing,
        "missing_%": missing_pct,
        "unique": df.nunique(),
    })

    quality_score = 100.0
    quality_score -= min(40, missing_pct.mean())
    quality_score -= min(20, (dup_count / max(n_rows, 1)) * 100)
    quality_score = max(0, round(quality_score, 1))

    return {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "duplicates": int(dup_count),
        "col_summary": col_summary,
        "numeric_stats": stats,
        "correlation": corr,
        "quality_score": quality_score,
    }
