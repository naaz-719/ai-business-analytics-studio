"""
ai_insights.py
AI-powered executive summaries, trend/opportunity/risk analysis, and
natural-language "Chat with Data" using the Gemini API.

Requires a GEMINI_API_KEY (set as an environment variable or entered in the
sidebar). Falls back to a rule-based summary if no key is provided so the
app remains usable offline / without an API key.
"""

import os
import pandas as pd
import numpy as np

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False


def configure_gemini(api_key: str = None):
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key or not GEMINI_AVAILABLE:
        return None
    genai.configure(api_key=key)
    return genai.GenerativeModel("gemini-1.5-flash")


def _dataset_context(df: pd.DataFrame, kpis: dict, roles: dict, max_rows: int = 15) -> str:
    sample = df.head(max_rows).to_string()
    kpi_str = "\n".join(f"- {k}: {v}" for k, v in kpis.items())
    role_str = "\n".join(f"- {k}: {v}" for k, v in roles.items() if v)
    return (
        f"Dataset shape: {df.shape[0]} rows x {df.shape[1]} columns\n\n"
        f"Detected business roles:\n{role_str}\n\n"
        f"Key metrics:\n{kpi_str}\n\n"
        f"Sample data (first {max_rows} rows):\n{sample}\n\n"
        f"Column dtypes:\n{df.dtypes.astype(str).to_string()}"
    )


def generate_executive_summary(df: pd.DataFrame, kpis: dict, roles: dict, model=None) -> str:
    context = _dataset_context(df, kpis, roles)

    if model is None:
        return _fallback_summary(df, kpis)

    prompt = f"""You are a senior business analyst. Based on the dataset context below, write a
concise executive summary (5-8 bullet points) covering:
1. Overall performance summary
2. Key trends observed
3. Notable opportunities
4. Potential risks
5. 2-3 concrete, actionable recommendations

Context:
{context}

Write in clear business language suitable for a leadership audience. Avoid restating raw numbers
without interpretation."""

    try:
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"(AI generation failed: {e})\n\n" + _fallback_summary(df, kpis)


def _fallback_summary(df: pd.DataFrame, kpis: dict) -> str:
    lines = ["**Executive Summary (rule-based, no AI key configured)**", ""]
    lines.append(f"- Dataset contains {kpis.get('total_records', len(df))} records.")
    if "total_revenue" in kpis:
        lines.append(f"- Total revenue: {kpis['total_revenue']:,.2f}")
    if "avg_transaction_value" in kpis:
        lines.append(f"- Average transaction value: {kpis['avg_transaction_value']:,.2f}")
    if "unique_customers" in kpis:
        lines.append(f"- Unique customers: {kpis['unique_customers']}")
    if "date_range" in kpis:
        lines.append(f"- Data spans: {kpis['date_range']}")
    lines.append("- Add a GEMINI_API_KEY in the sidebar to unlock full AI-generated narrative insights,")
    lines.append("  trend detection, opportunities, risks, and tailored recommendations.")
    return "\n".join(lines)


def chat_with_data(question: str, df: pd.DataFrame, roles: dict, model=None, history=None) -> str:
    if model is None:
        return ("AI chat requires a Gemini API key. Add one in the sidebar to ask natural-language "
                "questions about your data. In the meantime, use the SQL Workspace or Analyze tab.")

    context = _dataset_context(df, {}, roles, max_rows=25)
    history_str = ""
    if history:
        history_str = "\n".join(f"Q: {h['q']}\nA: {h['a']}" for h in history[-3:])

    prompt = f"""You are a data analyst assistant answering questions about a business dataset.

Dataset context:
{context}

Previous conversation:
{history_str}

User question: {question}

Answer precisely using only the data context provided. If the exact answer requires computation
you cannot verify from the sample, explain what calculation the user should run in the app's
Analyze or SQL Workspace tab instead of guessing. Keep the answer concise."""

    try:
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"AI request failed: {e}"
