"""FastAPI server exposing Data Agent Studio APIs and single-page web UI."""

import os
import time
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from data_agent.agents.data_agent import data_agent
from data_agent.agents.etl_analyst import etl_analyst, transform_load_tool
from data_agent.agents.sql_analyst import sql_analyst
from data_agent.config import (
    DATA_DIR,
    GRAPHS_DIR,
    PROJECT_ROOT,
    STATIC_DIR,
    get_db_config_from_env,
    get_settings,
)
from data_agent.tools.cache import get_cache
from data_agent.tools.database import DatabaseUtil
from data_agent.tools.etl import ETLTools
from data_agent.web.agent_runner import run_agent_pipeline
from data_agent.web.files_service import (
    list_data_files,
    preview_data_file,
    resolve_safe_data_path,
)

SCHEMA_CACHE_KEY = "data_agent:schema:public"
GRAPH_FILES = {
    "data_agent": GRAPHS_DIR / "data_agent_graph.png",
    "sql_analyst": GRAPHS_DIR / "sql_analyst_graph.png",
    "etl_analyst": GRAPHS_DIR / "etl_analyst_graph.png",
}

app = FastAPI(
    title="Data Agent Studio API",
    description="Web API and UI for the LangGraph SQL Analyst, ETL Analyst, and Router Data Agent.",
    version="0.2.0",
)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# -------------------------------- REQUEST MODELS -------------------------------- #


class AgentRunRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Natural language query or ETL instruction")
    mode: Literal["auto", "sql", "etl"] = Field(
        default="auto",
        description="Execution mode: auto router, sql analyst, or etl analyst",
    )


class SQLExecuteRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Read-only PostgreSQL query")
    limit: int = Field(default=200, ge=1, le=1000)


class ExtractRequest(BaseModel):
    url: str = Field(..., min_length=1, description="HTTP API endpoint returning JSON")
    output_folder: str = Field(default="data/extract", description="Target folder inside data/")
    format: Literal["csv", "json", "parquet"] = Field(default="csv")


class TransformRequest(BaseModel):
    input_file_path: str = Field(..., min_length=1, description="Dataset path inside data/")
    output_folder: str = Field(default="data/transform", description="Target folder inside data/")
    output_format: Literal["csv", "json", "parquet"] = Field(default="csv")
    instruction: str = Field(..., min_length=1, description="Natural language Pandas transformation")


# -------------------------------- ENDPOINTS -------------------------------- #


@app.get("/", include_in_schema=False)
def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="UI index.html not found.")
    return FileResponse(str(index_path))


@app.get("/api/health")
def health_check():
    settings = get_settings()
    db = DatabaseUtil(get_db_config_from_env())
    db_status = db.health_check()
    cache_status = get_cache().status()
    files = list_data_files()
    return {
        "status": "ok",
        "database": db_status,
        "cache": cache_status,
        "llm": {
            "provider": "DeepSeek",
            "models": {"low": settings.low_model, "high": settings.high_model},
            "api_key_configured": bool(settings.deepseek_api_key),
        },
        "data_files_count": len(files),
    }


@app.get("/api/schema")
def get_schema(refresh: bool = Query(default=False)):
    cache = get_cache()
    if not refresh:
        cached = cache.get(SCHEMA_CACHE_KEY)
        if cached is not None:
            return {**cached, "cached": True}

    db = DatabaseUtil(get_db_config_from_env())
    try:
        schema_data = db.get_structured_schema("public")
    except ConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Schema inspection failed: {exc}") from exc

    cache.set(SCHEMA_CACHE_KEY, schema_data, ttl_seconds=300)
    return {**schema_data, "cached": False}


@app.post("/api/sql/execute")
def execute_readonly_sql(payload: SQLExecuteRequest):
    start = time.perf_counter()
    db = DatabaseUtil(get_db_config_from_env())
    try:
        result = db.execute_readonly_query(payload.query, max_rows=payload.limit)
        result["duration_ms"] = int((time.perf_counter() - start) * 1000)
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"SQL execution error: {exc}") from exc


@app.post("/api/agent/run")
async def run_agent(payload: AgentRunRequest):
    try:
        result = await run_in_threadpool(run_agent_pipeline, payload.query, payload.mode)
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}") from exc


@app.get("/api/files")
def get_files():
    return {"data_dir": str(DATA_DIR), "files": list_data_files()}


@app.get("/api/files/preview")
def get_file_preview(
    path: str = Query(..., min_length=1),
    limit: int = Query(default=100, ge=1, le=500),
):
    try:
        return preview_data_file(path, limit=limit)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to preview file: {exc}") from exc


@app.post("/api/etl/extract")
async def run_etl_extract(payload: ExtractRequest):
    try:
        safe_folder = resolve_safe_data_path(payload.output_folder)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    rel_folder = os.path.relpath(safe_folder, str(PROJECT_ROOT))
    tools = ETLTools()
    message = await run_in_threadpool(tools.extract_load, payload.url, rel_folder, payload.format)
    if not message.startswith("Data successfully extracted"):
        raise HTTPException(status_code=400, detail=message)
    return {"status": "ok", "message": message, "output_folder": rel_folder}


@app.post("/api/etl/transform")
async def run_etl_transform(payload: TransformRequest):
    try:
        safe_input = resolve_safe_data_path(payload.input_file_path)
        safe_output = resolve_safe_data_path(payload.output_folder)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not os.path.isfile(safe_input):
        raise HTTPException(status_code=404, detail=f"Input file not found: {payload.input_file_path}")

    rel_input = os.path.relpath(safe_input, str(PROJECT_ROOT))
    rel_output = os.path.relpath(safe_output, str(PROJECT_ROOT))

    try:
        result = await run_in_threadpool(
            transform_load_tool.invoke,
            {
                "input_file_path": rel_input,
                "output_folder": rel_output,
                "output_format": payload.output_format,
                "user_question": payload.instruction,
            },
        )
        return {"status": "ok", "message": result, "output_folder": rel_output}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Transformation failed: {exc}") from exc


@app.get("/api/graphs")
def list_graphs():
    graphs_meta = [
        ("data_agent", "Data Agent Router", data_agent, "Routes user requests between SQL Analyst and ETL Analyst."),
        (
            "sql_analyst",
            "SQL Analyst Agent",
            sql_analyst,
            "Curates question, loads schema context, generates SQL, runs safety judge, executes & summarizes.",
        ),
        (
            "etl_analyst",
            "ETL Analyst Agent",
            etl_analyst,
            "ReAct loop orchestrating API extraction and Pandas transformation tools.",
        ),
    ]
    items = []
    for key, title, compiled, description in graphs_meta:
        mermaid_src = ""
        try:
            mermaid_src = compiled.get_graph().draw_mermaid()
        except Exception:
            mermaid_src = ""
        img_exists = GRAPH_FILES[key].is_file()
        items.append(
            {
                "id": key,
                "title": title,
                "description": description,
                "image_url": f"/api/graphs/image/{key}" if img_exists else None,
                "mermaid": mermaid_src,
            }
        )
    return {"graphs": items}


@app.get("/api/graphs/image/{graph_name}")
def get_graph_image(graph_name: str):
    file_path = GRAPH_FILES.get(graph_name)
    if not file_path or not file_path.is_file():
        raise HTTPException(status_code=404, detail="Graph image not found.")
    return FileResponse(str(file_path), media_type="image/png")


@app.post("/api/cache/clear")
def clear_cache():
    removed = get_cache().clear_prefix("data_agent:")
    return {"status": "ok", "removed_keys": removed}
