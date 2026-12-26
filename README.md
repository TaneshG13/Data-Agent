# Data Agent Studio

**An end-to-end multi-agent AI Data Engineering platform built with LangGraph, PostgreSQL, Pandas, FastAPI, and Redis-backed caching.**

Data Agent Studio unifies two core data-engineering workflows behind a single natural-language router and interactive web workbench:

1. **Automated SQL Analytics (`sql_analyst`)**: Translates natural-language analytical questions into PostgreSQL queries using live schema introspection, enforces read-only safety via a dual LLM + deterministic guardrail pipeline, executes against PostgreSQL, and synthesizes user-friendly insights.
2. **Automated API & Pandas ETL (`etl_analyst`)**: Orchestrates a ReAct tool-calling loop that extracts JSON payloads from REST APIs (`extract_load_tool`), generates and executes Pandas transformation pipelines (`transform_load_tool`), and persists datasets in CSV, JSON Lines, or Parquet formats.

---

## Table of Contents

- [Problem Statement & What This Project Solves](#problem-statement--what-this-project-solves)
- [System Architecture](#system-architecture)
- [Multi-Agent Design & Model Tiering](#multi-agent-design--model-tiering)
- [Data Agent Studio UI](#data-agent-studio-ui)
- [Security & Reliability Engineering](#security--reliability-engineering)
- [Evaluation & Measured Results](#evaluation--measured-results)
- [Warehouse Data Model](#warehouse-data-model)
- [Repository Layout](#repository-layout)
- [Quickstart & Deployment](#quickstart--deployment)
- [CLI & API Reference](#cli--api-reference)
- [Verification & Testing](#verification--testing)

---

## Problem Statement & What This Project Solves

### The Problem

Data engineering and analytics teams repeatedly hit four operational bottlenecks when enabling self-service data workflows:

1. **Analytics Bottleneck**: Non-technical stakeholders and product teams depend on engineers to write ad-hoc PostgreSQL joins and aggregations across normalized warehouse tables, slowing down decision cycles.
2. **Unsafe Text-to-SQL Execution**: Naive LLM-to-SQL prototypes execute raw model output directly against production databases—creating severe risks from prompt injection, destructive DML/DDL statements (`DROP`, `DELETE`, `TRUNCATE`), or stacked SQL queries.
3. **Fragmented ETL & Exploration Tooling**: Extracting JSON from external REST APIs, writing one-off Pandas transformations, inspecting schemas, and previewing intermediate datasets usually require jumping between terminal scripts, notebooks, and database GUIs.
4. **Opaque "Black-Box" Agent Runs**: Standard chat-only agent demos hide intermediate state—making it difficult for engineers to audit *why* a route was chosen, *what* SQL or Pandas code was generated, or *whether* safety checks actually ran.

### What Data Agent Studio Solves

| Pain Point | How Data Agent Studio Solves It | Concrete Mechanism |
| :--- | :--- | :--- |
| **Manual SQL Bottlenecks** | Natural-language to PostgreSQL analytics with live schema grounding | `sql_analyst` curates questions, inspects `public` schema + 5 sample rows per table, generates SQL via `deepseek-v4-pro`, and summarizes results in plain English |
| **Destructive LLM SQL Risk** | Defense-in-depth read-only execution | Combines LLM `JudgeSchema` gating (`is_safe_sql`), deterministic parser checks (`validate_readonly_sql`), and PostgreSQL `BEGIN READ ONLY;` rollback-only transactions |
| **Disjointed ETL Scripting** | Unified ReAct ETL agent + interactive file workbench | `etl_analyst` chains API extraction (`extract_load_tool`) and Pandas codegen (`transform_load_tool`) across CSV, JSON Lines, and Parquet inside a path-confined `data/` workspace |
| **Zero Agent Observability** | Full-stack **Data Agent Studio** UI & instrumented runner | `agent_runner.py` captures node-by-node traces, SQL safety judge comments, generated code, and execution latency, surfaced live alongside a SQL Workbench and Schema Explorer |
| **Repeated Schema Introspection Overhead** | Non-blocking Redis-first caching | `CacheBackend` caches structured PostgreSQL schema metadata in Redis (`REDIS_URL`) with automatic thread-safe in-memory TTL fallback |

---

## System Architecture

```mermaid
flowchart TB
    User["Data Engineer / Analyst"] -->|"Browser (1440px SPA)"| WebUI["Static Web UI\n(src/data_agent/web/static)"]
    User -->|"CLI (data-agent)"| CLI["CLI Entrypoint\n(src/data_agent/__init__.py)"]

    WebUI -->|"REST / JSON"| API["FastAPI Control Plane\n(data_agent.web.app)"]
    CLI -->|"--ui / --query"| API
    CLI -->|"Direct Invocation"| Runner["Instrumented Runner\n(agent_runner.py)"]
    API --> Runner

    subgraph Orchestration["LangGraph Multi-Agent Layer"]
        Runner --> Router["Data Agent Router\n(router_node)"]
        Router -->|"route = sql"| SQLAgent["SQL Analyst Graph\n(7-node deterministic pipeline)"]
        Router -->|"route = etl"| ETLAgent["ETL Analyst Graph\n(ReAct LLM <-> Tool loop)"]
    end

    subgraph Infrastructure["Tools, Caching & Storage"]
        SQLAgent --> DBUtil["DatabaseUtil & SQL Guard\n(tools/database.py)"]
        API --> DBUtil
        API --> Cache["CacheBackend\n(Redis-first + TTL Fallback)"]
        ETLAgent --> ETLTools["ETLTools\n(tools/etl.py)"]
        API --> FilesSvc["Files Service\n(Path-confined data/ browser)"]
        DBUtil --> PG[("PostgreSQL\npublic schema")]
        ETLTools --> Lake[("data/ Storage\nCSV / JSON / Parquet")]
        FilesSvc --> Lake
    end
```

### Request Lifecycle

1. **Ingress & Dispatch**: Requests enter via the **Data Agent Studio** web UI (`/`), REST API (`/api/agent/run`), or `data-agent --query` CLI.
2. **Intent Classification**: `router_node` classifies intent using structured Pydantic output (`RouterSchema`) into `sql` or `etl`.
3. **Instrumented Execution**: `run_agent_pipeline` captures node-by-node execution steps, latency (`duration_ms`), generated SQL, safety judge feedback, and ETL tool invocations—exposing full observability without mutating the underlying LangGraph contracts.
4. **Caching Layer**: Schema introspection (`GET /api/schema`) uses `CacheBackend` (`utils` / `tools/cache.py`), attempting Redis (`REDIS_URL`) with a 0.5s connect timeout and transparently falling back to a thread-safe in-memory TTL cache when Redis is offline.

---

## Multi-Agent Design & Model Tiering

To balance reasoning accuracy, latency, and inference cost, tasks are partitioned across two DeepSeek model tiers in `data_agent.tools.llm.pick_llm`:

| Tier | Model ID | Assigned Responsibilities |
| :--- | :--- | :--- |
| **`low`** | `deepseek-flash` | Intent routing (`router_node`), question curation (`curate_ques`), ETL tool orchestration (`llm_node`), final answer synthesis (`represent_final_answer`) |
| **`high`** | `deepseek-v4-pro` | PostgreSQL query generation (`generate_sql`), SQL safety judging (`is_safe_sql`), Pandas transformation codegen (`transform_load_tool`) |

### Compiled Agent Topologies

| Router (`data_agent`) | SQL Analyst (`sql_analyst`) | ETL Analyst (`etl_analyst`) |
| :---: | :---: | :---: |
| ![Data Agent Router Graph](docs/assets/graphs/data_agent_graph.png) | ![SQL Analyst Graph](docs/assets/graphs/sql_analyst_graph.png) | ![ETL Analyst Graph](docs/assets/graphs/etl_analyst_graph.png) |

---

## Data Agent Studio UI

The FastAPI server mounts a zero-build single-page application (`src/data_agent/web/static/`) providing four integrated workspaces:

### 1. Agent Studio — Natural-Language Dispatch & Execution Trace
Run queries in **Auto Router**, **SQL Analyst**, or **ETL Analyst** mode with live node-by-node trace inspection, generated SQL review, SQL Judge safety verdicts, and ETL tool payloads.

![Agent Studio UI](docs/assets/screenshots/agent-studio.png)

### 2. SQL Workbench — Live PostgreSQL Schema Explorer & Read-Only Editor
Browse tables, column types, and row counts in the `public` schema, execute validated read-only SQL (`Ctrl+Enter`), inspect tabular results, and export results to CSV.

![SQL Workbench UI](docs/assets/screenshots/sql-workbench.png)

### 3. ETL & Data Files — API Extraction, Pandas AI Transforms & Dataset Previewer
Extract JSON endpoints into `data/`, run LLM-generated Pandas transformations on existing files, and preview CSV/JSON/Parquet datasets inline.

![ETL Studio UI](docs/assets/screenshots/etl-studio.png)

### 4. Graphs & System — Runtime Diagnostics, Cache Control & Graph Topology
Inspect live PostgreSQL health, DeepSeek configuration status, Redis/in-memory cache telemetry, and compiled LangGraph architectures.

![Graphs and System UI](docs/assets/screenshots/graphs-system.png)

---

## Security & Reliability Engineering

| Control Layer | Implementation | Protection Guarantee |
| :--- | :--- | :--- |
| **1. LLM Safety Judge** | `is_safe_sql` (`JudgeSchema`) | Evaluates generated SQL before execution; routes unsafe queries to `canceled_sql`. |
| **2. Deterministic SQL Validator** | `validate_readonly_sql` (`database.py`) | Strips SQL comments and string literals, rejects stacked `;` statements, enforces `SELECT`/`WITH`/`EXPLAIN`/`SHOW` entry tokens, and blocks DML/DDL keywords (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `TRUNCATE`, `CREATE`, `GRANT`, `COPY`, etc.). |
| **3. Database Transaction Lock** | `DatabaseUtil.execute_readonly_query` | Executes queries inside `BEGIN READ ONLY;` and rolls back on completion so even undetected side effects cannot commit. |
| **4. Path Traversal Guard** | `resolve_safe_data_path` (`files_service.py`) | Canonicalizes paths with `os.path.realpath` and rejects any read/write escaping `data/`. |
| **5. Resilient Caching** | `CacheBackend` (`tools/cache.py`) | Uses Redis when reachable; degrades gracefully to thread-safe in-memory TTL storage with zero downtime. |

---

## Evaluation & Measured Results

All measurements below were observed directly against the local **PostgreSQL 18.7** warehouse (`61,073` total rows across 5 tables), FastAPI `TestClient` / Uvicorn runtime, and `pytest` suite.

### 1. Live Warehouse & Runtime Benchmarks

| Evaluation Metric | Observed Result | Test Conditions / Scope |
| :--- | :--- | :--- |
| **Warehouse Scale Seeded** | `61,073` total rows (`users`: `10,000`, `vehicles`: `3,000`, `rides`: `20,000`, `payments`: `16,073`, `ratings`: `12,000`) | Loaded into PostgreSQL 18.7 `public` schema via `COPY` |
| **Schema Introspection (Cold)** | `171.04 ms` | `GET /api/schema` uncached live `information_schema` + sample row scan |
| **Schema Introspection (Cached)** | `3.75 ms` (**~45.6× speedup**) | `GET /api/schema` served from `CacheBackend` (in-memory TTL fallback when Redis is offline) |
| **Read-Only Aggregation Query** | `112 ms` (`102 ms` in UI capture) | `POST /api/sql/execute` aggregating `16,073` `payments` rows inside `BEGIN READ ONLY` |
| **ETL Dataset Preview** | `20` total rows (`name`, `url`) | `GET /api/files/preview?path=extract/extracted_data.csv` via Pandas |

### 2. Automated Verification & Security Gate Results

| Suite / Check | Result | Verified Coverage |
| :--- | :--- | :--- |
| **`tests/test_sql_safety.py`** | `14 passed` | Accepts `SELECT`, `WITH` CTEs, `EXPLAIN`, `SHOW`, and keywords inside string literals; rejects empty input, `DELETE`, `DROP`, `INSERT`, `UPDATE`, `TRUNCATE`, `ALTER`, and stacked `;` statements |
| **`tests/test_cache_and_etl.py`** | `4 passed` | Redis offline fallback + TTL prefix clearing, `../` path traversal rejection, `data/` file listing/preview, and mocked HTTP `ETLTools.extract_load` + `transform_load_context` |
| **`tests/test_web_api.py`** | `4 passed` | Static UI serving (`/`), live PostgreSQL `/api/health`, `/api/schema` cache hit/miss, live `/api/sql/execute` + `DROP TABLE` rejection (`400`), `/api/files`, `/api/graphs`, and mocked SQL/ETL trace extraction via `/api/agent/run` |
| **Total `pytest` Suite** | **`22 passed, 0 failed`** (`5.38s`) | Deterministic unit + live PostgreSQL API checks (LLM inference calls mocked in `/api/agent/run` tests to keep CI deterministic and offline-safe) |
| **Static & Packaging Checks** | `0 errors` | `py_compile` across all `19` Python files in `src/` & `scripts/`, `node --check` on `app.js`, and `data-agent.exe --help` |

---

## Warehouse Data Model

The repository ships with a synthetic ride-sharing analytics warehouse seeded via `scripts/seed_db.py` into PostgreSQL `public`:

```mermaid
erDiagram
    USERS ||--o{ VEHICLES : "drives (driver_id)"
    USERS ||--o{ RIDES : "requests (rider_id)"
    USERS ||--o{ RIDES : "fulfills (driver_id)"
    RIDES ||--o{ PAYMENTS : "settled_by (ride_id)"
    USERS ||--o{ PAYMENTS : "pays (user_id)"
    RIDES ||--o{ RATINGS : "reviewed_in (ride_id)"
    USERS ||--o{ RATINGS : "authors (rider_id)"
    USERS ||--o{ RATINGS : "receives (driver_id)"
```

| Table | Seed File | Key Attributes |
| :--- | :--- | :--- |
| `public.users` | `data/users.csv` | `user_id` (PK), `first_name`, `last_name`, `email`, `city`, `province`, `user_type`, `signup_date`, `is_active` |
| `public.vehicles` | `data/vehicles.csv` | `vehicle_id` (PK), `driver_id` (FK), `make`, `model`, `year`, `license_plate`, `color`, `is_active` |
| `public.rides` | `data/rides.csv` | `ride_id` (PK), `rider_id` (FK), `driver_id` (FK), `requested_at`, `distance_km`, `fare`, `surge_multiplier`, `status` |
| `public.payments` | `data/payments.csv` | `payment_id` (PK), `ride_id` (FK), `user_id` (FK), `amount`, `payment_method`, `payment_status`, `transaction_id` |
| `public.ratings` | `data/ratings.csv` | `rating_id` (PK), `ride_id` (FK), `rider_id` (FK), `driver_id` (FK), `rating` (1–5), `comment`, `rated_at` |

---

## Repository Layout

```text
data-agent/
├── pyproject.toml                  # PEP 621 metadata, uv_build config, CLI script & pytest settings
├── requirements.txt                # Pinned Python dependencies
├── .env.example                    # Environment variable template
├── README.md                       # System architecture, design rationale & UI guide
│
├── src/
│   └── data_agent/
│       ├── __init__.py             # `data-agent` CLI entrypoint (--ui / --query)
│       ├── config.py               # Centralized Settings, DB config, and canonical Path constants
│       ├── agents/
│       │   ├── data_agent.py       # Top-level Router LangGraph
│       │   ├── sql_analyst.py      # 7-node SQL Analyst LangGraph
│       │   └── etl_analyst.py      # ReAct ETL Analyst LangGraph
│       ├── schemas/
│       │   └── agent_state.py      # Pydantic graph state & structured LLM output contracts
│       ├── tools/
│       │   ├── database.py         # PostgreSQL introspection & read-only query executor
│       │   ├── etl.py              # HTTP JSON extraction & Pandas code execution
│       │   ├── llm.py              # DeepSeek low/high tier model factory
│       │   └── cache.py            # Redis-first TTL cache with memory fallback
│       └── web/
│           ├── app.py              # FastAPI REST endpoints & static UI mount
│           ├── agent_runner.py     # Instrumented execution wrapper with trace extraction
│           ├── files_service.py    # Path-safe data/ file listing & tabular previews
│           └── static/             # Single-page web UI (index.html, styles.css, app.js)
│
├── scripts/
│   ├── seed_db.py                  # DDL creation + PostgreSQL COPY bulk loader
│   └── export_graphs.py            # Exports compiled LangGraph Mermaid PNGs
│
├── data/                           # Seed CSVs & extracted/transformed ETL outputs
├── docs/
│   └── assets/
│       ├── graphs/                 # Compiled LangGraph diagrams
│       └── screenshots/            # Live Data Agent Studio UI captures
└── tests/
    ├── test_sql_safety.py          # Read-only SQL validator unit tests
    ├── test_cache_and_etl.py       # Cache fallback, ETLTools & path-traversal tests
    └── test_web_api.py             # FastAPI endpoint, live DB & mocked trace tests
```

---

## Quickstart & Deployment

### 1. Local Infrastructure (Docker Compose)

```yaml
services:
  postgres:
    image: postgres:16
    environment:
      POSTGRES_USER: postgres
      POSTGRES_PASSWORD: your_postgres_password_here
      POSTGRES_DB: postgres
    ports:
      - "5432:5432"

  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"
```

### 2. Environment & Installation

```bash
cp .env.example .env
# Populate DEEPSEEK_API_KEY and PostgreSQL credentials in .env

uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

### 3. Seed PostgreSQL & Launch the UI

```bash
# 1. Create tables & load data/*.csv into PostgreSQL
.venv/Scripts/python.exe scripts/seed_db.py

# 2. Launch Data Agent Studio (via CLI entrypoint or Uvicorn)
.venv/Scripts/data-agent.exe --ui --host 127.0.0.1 --port 8000
# Or:
.venv/Scripts/python.exe -m uvicorn data_agent.web.app:app --host 127.0.0.1 --port 8000 --reload
```

Open **`http://127.0.0.1:8000`** in your browser.

---

## CLI & API Reference

### Programmatic & CLI Usage

```python
from data_agent.web.agent_runner import run_agent_pipeline

result = run_agent_pipeline(
    query="What are the different types of Payment Methods we have in our database?",
    mode="auto",
)
print(result["route"], result["final_answer"])
```

```bash
# Run a one-off query from the terminal with full JSON trace output
.venv/Scripts/data-agent.exe -q "Show top 5 cities by ride revenue" -m sql --json
```

### REST Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Serves Data Agent Studio SPA |
| `GET` | `/api/health` | PostgreSQL, DeepSeek key, cache backend & file count diagnostics |
| `GET` | `/api/schema?refresh=false` | Returns cached/live PostgreSQL `public` schema metadata |
| `POST` | `/api/sql/execute` | Executes validated read-only SQL inside `BEGIN READ ONLY` |
| `POST` | `/api/agent/run` | Runs `auto`, `sql`, or `etl` LangGraph pipeline with execution trace |
| `GET` | `/api/files` | Lists datasets under `data/` |
| `GET` | `/api/files/preview?path=...` | Returns tabular preview of CSV, JSON, or Parquet files |
| `POST` | `/api/etl/extract` | Extracts JSON API endpoint into `data/` |
| `POST` | `/api/etl/transform` | Generates & runs Pandas transformation via `transform_load_tool` |
| `GET` | `/api/graphs` | Returns LangGraph Mermaid definitions & image URLs |
| `POST` | `/api/cache/clear` | Invalidates cached `data_agent:*` keys |

---

## Verification & Testing

Run the full unit and API integration test suite:

```bash
.venv/Scripts/python.exe -m pytest -v
```

To regenerate LangGraph architecture diagrams after modifying any graph:

```bash
.venv/Scripts/python.exe scripts/export_graphs.py
```
