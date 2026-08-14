<<<<<<< HEAD
# AI Business Analytics Studio

A Python/Streamlit platform that turns raw business data into actionable insights —
from raw file upload to AI-generated executive summaries, forecasts, and exportable reports.

**Workflow:** Upload → Profile → Clean → Analyze → Ask AI → Predict → Detect → Report

## Features

| Module | What it does |
|---|---|
| 📤 Upload | CSV, Excel (multi-sheet), JSON, SQLite, and arbitrary SQL connections |
| 🔍 Profile | Data quality score, missing values, duplicates, stats, correlation matrix |
| 🧹 Clean & Transform | Missing-value handling, duplicates, outliers, dtype conversion, transforms, filters — fully undoable |
| 📊 Analyze | KPI dashboard + 14 chart types (line, bar, grouped bar, pie, scatter, histogram, box, heatmap, area, treemap, funnel, sunburst, violin, gauge) |
| 🤖 AI Insights | Gemini-powered executive summary: trends, opportunities, risks, recommendations |
| 💬 Chat with Data | Natural-language Q&A grounded in your dataset |
| 🔮 Forecast | Linear Trend, Moving Average, Holt-Winters — with backtesting (MAE/MAPE/RMSE) and confidence intervals |
| 🚨 Anomaly Detection | Time-series spike/drop detection, Z-score, IQR, Isolation Forest (multivariate) |
| 👥 Customer Analytics | RFM segmentation, CLV estimation, churn-risk scoring, cohort retention |
| 📦 Product Analytics | Best/slow sellers, margin analysis, ABC (Pareto) classification |
| 🗄️ SQL Workspace | Query your loaded dataset directly with SQL (SQLite dialect) |
| 📄 Report Generator | Export PDF, Excel, CSV, and PowerPoint reports |

### What makes it different

The app doesn't assume a fixed schema. `modules/data_utils.py` uses **semantic column
mapping** — fuzzy keyword + dtype matching — to auto-detect business roles (revenue,
date, customer_id, product, etc.) regardless of how columns are named in the source
file. Every analytics module reads from this role map, so the same app works across
different datasets without code changes. The role mapping is also editable in the
Upload tab if auto-detection gets something wrong.

## Project Structure

```
ai_business_analytics_studio/
├── app.py                  # Main Streamlit app (12 tabs)
├── requirements.txt
├── Dockerfile
├── sample_data/
│   └── sample_sales.csv    # Synthetic dataset to test the app immediately
└── modules/
    ├── data_utils.py       # Loaders + semantic column mapping + profiling
    ├── cleaning.py         # Undoable clean/transform operations
    ├── analytics.py        # KPIs + 14 chart builders
    ├── forecasting.py      # 3 forecast models + backtesting
    ├── anomaly.py          # Z-score, IQR, Isolation Forest, time-series anomalies
    ├── customer.py         # RFM, CLV, churn risk, cohort retention
    ├── product.py          # Best/slow movers, margin, ABC classification
    ├── ai_insights.py      # Gemini executive summary + chat with data
    └── reports.py          # PDF / Excel / CSV / PPTX export
```

## Setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`.

### AI features (optional) — using a .env file (recommended)

Copy the template and fill in your key:
```bash
cp .env.example .env
```
Edit `.env`:
```
GEMINI_API_KEY=your_actual_key_here
```
Get a free key at https://aistudio.google.com/apikey. Both `app.py` and `pipeline.py`
auto-load `.env` on startup via `python-dotenv` — no need to paste the key into the
sidebar or set a PowerShell environment variable every session.

You can still override it per-session in the app's sidebar "AI Settings" panel if
you want to use a different key temporarily.

Without any key configured, the app still runs fully — AI Insights falls back to a
rule-based summary, and Chat with Data will prompt you to add a key.

## Docker

```bash
docker build -t ai-business-analytics-studio .
docker run -p 8501:8501 ai-business-analytics-studio
```

## Try it immediately

A synthetic dataset is included at `sample_data/sample_sales.csv` — upload it in the
Upload tab to explore every module without needing your own data first.

## Tech Stack

Python • Streamlit • Pandas • NumPy • Plotly • Scikit-learn • SQLAlchemy • SQLite •
Gemini API • ReportLab • OpenPyXL • python-pptx • statsmodels • Docker

## 🤖 Automation Layer (`pipeline.py`)

The interactive Streamlit app (`app.py`) is one way to use this project. The other is
**`pipeline.py`** — a standalone script with zero UI and zero manual clicks, built for
scheduled/unattended execution. It reuses the exact same `modules/` logic as the app
(cleaning, anomaly detection, forecasting, AI insights, PDF export) but runs end-to-end
from the command line and can be triggered on a schedule.

**What it does automatically, on every run:**
1. Loads fresh data from a configured source
2. Cleans it (missing values, duplicates, outliers)
3. Runs anomaly detection — if spikes/drops are found, it fires an **urgent alert email**
4. Forecasts the next N periods, with backtested accuracy metrics
5. Generates an AI executive summary (Gemini)
6. Builds a PDF report
7. Emails the report to configured recipients
8. Logs every run (success/failure, rows processed, anomalies found) to `pipeline_log.csv` for audit history

### Configure it

Copy the example config and fill in your email credentials (use a Gmail **app password**,
never your real password: https://myaccount.google.com/apppasswords):

```bash
cp pipeline_config.example.json pipeline_config.json
```

Edit `pipeline_config.json`:
```json
{
  "source_path": "sample_data/sample_sales.csv",
  "email": {
    "enabled": true,
    "sender_email": "you@gmail.com",
    "sender_app_password": "xxxx xxxx xxxx xxxx",
    "recipients": ["you@example.com"],
    "alert_recipients": ["you@example.com"]
  },
  "gemini_api_key": "your_key_here"
}
```

### Run it manually (test)

```bash
python pipeline.py --source sample_data/sample_sales.csv
```

### Run it on a schedule (Windows — fully unattended)

Right-click `setup_scheduled_task.bat` → **Run as administrator**. This registers a
Windows Task Scheduler job that runs `pipeline.py` every day at 8:00 AM automatically,
even with VS Code closed. Remove it anytime with:
```powershell
schtasks /delete /tn "AIBusinessAnalyticsPipeline" /f
```

### Run it via n8n (cross-platform, webhook/event-triggered)

Since `pipeline.py` is a plain CLI script, it drops directly into an n8n workflow using
an **Execute Command** node:
```
python pipeline.py --config pipeline_config.json
```
Chain this after a **Cron node** (scheduled) or a **Webhook node** (event-triggered —
e.g. fire whenever a new row lands in a connected Google Sheet or database). This is the
same integration pattern used in this project's companion app, HirePilot AI.

### Why this matters (positioning for interviews)

This is the difference between a **dashboard** (a tool a human operates) and an
**automation pipeline** (a system that runs itself and only surfaces a human when
something needs attention — an anomaly). The architecture supports both from the same
codebase: `app.py` for interactive exploration, `pipeline.py` for unattended operation,
sharing one `modules/` logic layer so there's no duplicated code between them.

## Notes / Known Limitations

- **Semantic column mapping is heuristic, not perfect.** For unusual datasets (e.g. a
  Netflix-style catalog with a `country` column, no real sales columns at all), some
  roles may resolve to `None` — that's expected and safe. All numeric roles
  (`revenue`, `quantity`, `cost`, `profit`) are dtype-checked before use, so a text
  column can never be mistakenly summed as if it were numeric (this was fixed after
  an early bug where "count" matched as a substring inside "country").
- SQL Connection mode requires the appropriate DB driver installed (e.g. `psycopg2` for Postgres, `pymysql` for MySQL) — add to `requirements.txt` as needed.
- Cohort retention and RFM segmentation need a real `customer_id` + `date` + `revenue` — auto-mapping can be overridden in the Upload tab if your columns are named unusually.
- Isolation Forest anomaly detection needs at least ~10 rows of complete data in the selected columns.
- Forecast backtesting requires enough historical points (≥ ~10) to hold out a test window; on very small datasets it will silently skip the backtest section.
=======
# ai-business-analytics-studio
>>>>>>> aabf864887e0fc12d23293e73d9ada777828c3e1
