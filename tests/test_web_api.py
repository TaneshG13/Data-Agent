"""Tests for FastAPI Data Agent Studio endpoints, live DB schema/SQL, and mocked agent traces."""

from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from data_agent.web.app import app

client = TestClient(app)


def test_root_serves_ui_html():
    res = client.get("/")
    assert res.status_code == 200
    assert "Data Agent Studio" in res.text


def test_health_and_schema_and_live_sql_endpoints():
    health = client.get("/api/health")
    assert health.status_code == 200
    payload = health.json()
    assert payload["status"] == "ok"
    assert "database" in payload
    assert "cache" in payload
    assert "llm" in payload

    if payload["database"]["connected"]:
        client.post("/api/cache/clear")
        s1 = client.get("/api/schema")
        assert s1.status_code == 200
        assert s1.json()["cached"] is False
        table_names = {t["name"] for t in s1.json()["tables"]}
        assert {"users", "vehicles", "rides", "payments", "ratings"}.issubset(table_names)

        s2 = client.get("/api/schema")
        assert s2.status_code == 200
        assert s2.json()["cached"] is True

        sql_ok = client.post(
            "/api/sql/execute",
            json={"query": "SELECT COUNT(*) AS cnt FROM public.users;", "limit": 10},
        )
        assert sql_ok.status_code == 200
        assert sql_ok.json()["columns"] == ["cnt"]
        assert len(sql_ok.json()["rows"]) == 1

    sql_bad = client.post(
        "/api/sql/execute",
        json={"query": "DROP TABLE public.users;", "limit": 10},
    )
    assert sql_bad.status_code == 400


def test_files_and_graphs_endpoints():
    files_res = client.get("/api/files")
    assert files_res.status_code == 200
    assert len(files_res.json()["files"]) >= 1

    preview_res = client.get("/api/files/preview", params={"path": "extract/extracted_data.csv", "limit": 3})
    assert preview_res.status_code == 200
    assert len(preview_res.json()["rows"]) == 3

    traversal_res = client.get("/api/files/preview", params={"path": "../pyproject.toml"})
    assert traversal_res.status_code == 400

    graphs_res = client.get("/api/graphs")
    assert graphs_res.status_code == 200
    graph_ids = {g["id"] for g in graphs_res.json()["graphs"]}
    assert graph_ids == {"data_agent", "sql_analyst", "etl_analyst"}

    img_res = client.get("/api/graphs/image/data_agent")
    assert img_res.status_code == 200
    assert img_res.headers["content-type"] == "image/png"


def test_agent_run_sql_and_etl_traces_mocked():
    fake_router_result = MagicMock()
    fake_router_result.route_response = "sql"

    fake_sql_response = {
        "curated_ques": "List distinct payment methods",
        "generated_sql_query": "SELECT DISTINCT payment_method FROM public.payments LIMIT 10;",
        "is_safe": "Yes",
        "comments": "Read-only SELECT query",
        "sql_query_execution_result": "[('credit_card',), ('paypal',)]",
        "final_answer": "Available payment methods include credit_card and paypal.",
    }

    with patch("data_agent.web.agent_runner.router_node", return_value=fake_router_result), patch(
        "data_agent.web.agent_runner.sql_analyst.invoke", return_value=fake_sql_response
    ):
        res = client.post("/api/agent/run", json={"query": "What payment methods exist?", "mode": "auto"})

    assert res.status_code == 200
    body = res.json()
    assert body["route"] == "sql"
    assert body["sql_details"]["is_safe"] == "Yes"
    assert "credit_card" in body["final_answer"]

    ai_tool_call = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "call_1",
                "name": "extract_load_tool",
                "args": {
                    "url": "https://pokeapi.co/api/v2/pokemon",
                    "output_folder": "data/extract",
                    "format": "csv",
                },
            }
        ],
    )
    tool_msg = ToolMessage(content="Data successfully extracted", tool_call_id="call_1")
    ai_final = AIMessage(content="Extracted Pokemon data to data/extract/extracted_data.csv.")

    with patch(
        "data_agent.web.agent_runner.etl_analyst.invoke",
        return_value={"messages": [HumanMessage(content="Extract"), ai_tool_call, tool_msg, ai_final]},
    ):
        res_etl = client.post("/api/agent/run", json={"query": "Extract pokemon", "mode": "etl"})

    assert res_etl.status_code == 200
    etl_body = res_etl.json()
    assert etl_body["route"] == "etl"
    assert len(etl_body["etl_details"]["tool_calls"]) == 1
    assert etl_body["etl_details"]["tool_calls"][0]["name"] == "extract_load_tool"
