"""Instrumented agent runner capturing node-by-node execution telemetry."""

import time
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from data_agent.agents.data_agent import router_node
from data_agent.agents.etl_analyst import etl_analyst
from data_agent.agents.sql_analyst import sql_analyst
from data_agent.schemas.agent_state import DataAgentSchema


def _run_sql_with_trace(query: str, steps: list[dict[str, str]]) -> dict[str, Any]:
    """Invoke sql_analyst and extract full intermediate reasoning artifacts."""
    input_schema = {
        "messages": [],
        "user_question": query,
        "curated_ques": "",
        "prompt_query_context": "",
        "generated_sql_query": "",
        "is_safe": "No",
        "comments": "",
        "sql_query_execution_result": "",
        "final_answer": "",
    }
    response = sql_analyst.invoke(input_schema)

    is_safe = response.get("is_safe", "No")
    steps.extend(
        [
            {
                "node": "curate_ques",
                "status": "completed",
                "summary": response.get("curated_ques", ""),
            },
            {
                "node": "prompt_query_context",
                "status": "completed",
                "summary": "Loaded PostgreSQL public schema & sample context",
            },
            {
                "node": "generate_sql",
                "status": "completed",
                "summary": response.get("generated_sql_query", ""),
            },
            {
                "node": "is_safe_sql",
                "status": "completed" if str(is_safe).lower() == "yes" else "blocked",
                "summary": f"Safe: {is_safe} — {response.get('comments', '')}",
            },
        ]
    )

    if str(is_safe).lower() == "yes":
        steps.extend(
            [
                {
                    "node": "execute_sql",
                    "status": "completed",
                    "summary": "Executed read-only SQL query against PostgreSQL",
                },
                {
                    "node": "represent_final_answer",
                    "status": "completed",
                    "summary": "Formatted final natural-language answer",
                },
            ]
        )
    else:
        steps.append(
            {
                "node": "canceled_sql",
                "status": "blocked",
                "summary": response.get("comments", "Query blocked by SQL Judge"),
            }
        )

    return {
        "route": "sql",
        "final_answer": response.get("final_answer", ""),
        "steps": steps,
        "sql_details": {
            "curated_question": response.get("curated_ques", ""),
            "generated_sql": response.get("generated_sql_query", ""),
            "is_safe": is_safe,
            "safety_comments": response.get("comments", ""),
            "raw_result": response.get("sql_query_execution_result", ""),
        },
        "etl_details": None,
    }


def _run_etl_with_trace(query: str, steps: list[dict[str, str]]) -> dict[str, Any]:
    """Invoke etl_analyst and extract tool calls, generated Pandas code, and messages."""
    response = etl_analyst.invoke({"messages": [HumanMessage(content=query)]})
    messages = response.get("messages", [])

    tool_calls_by_id: dict[str, dict[str, Any]] = {}
    ordered_tools: list[dict[str, Any]] = []
    message_trace: list[dict[str, str]] = []

    for msg in messages:
        role = msg.__class__.__name__
        content = getattr(msg, "content", "")
        message_trace.append({"role": role, "content": str(content)})

        msg_tool_calls = getattr(msg, "tool_calls", None) or []
        for tc in msg_tool_calls:
            entry = {
                "id": tc.get("id", ""),
                "name": tc.get("name", ""),
                "args": tc.get("args", {}),
                "output": "",
            }
            tool_calls_by_id[entry["id"]] = entry
            ordered_tools.append(entry)

        if isinstance(msg, ToolMessage):
            tc_id = getattr(msg, "tool_call_id", "")
            if tc_id in tool_calls_by_id:
                tool_calls_by_id[tc_id]["output"] = str(content)

    for tc in ordered_tools:
        steps.append(
            {
                "node": f"tool:{tc['name']}",
                "status": "completed",
                "summary": tc["output"][:220] if tc["output"] else "Tool executed",
            }
        )

    final_answer = ""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and getattr(msg, "content", ""):
            final_answer = str(msg.content)
            break

    steps.append(
        {
            "node": "etl_response",
            "status": "completed",
            "summary": "ETL Analyst completed request",
        }
    )

    return {
        "route": "etl",
        "final_answer": final_answer,
        "steps": steps,
        "sql_details": None,
        "etl_details": {
            "tool_calls": ordered_tools,
            "message_trace": message_trace,
        },
    }


def run_agent_pipeline(query: str, mode: str = "auto") -> dict[str, Any]:
    """
    Execute the requested Data Agent pipeline (auto, sql, or etl) and return
    both the final answer and structured intermediate telemetry.
    """
    start = time.perf_counter()
    normalized_mode = (mode or "auto").strip().lower()
    if normalized_mode not in {"auto", "sql", "etl"}:
        raise ValueError(f"Unsupported agent mode: {mode}")

    steps: list[dict[str, str]] = []

    if normalized_mode == "auto":
        router_state = DataAgentSchema(
            messages=[HumanMessage(content=query)],
            route_response="",
        )
        routed = router_node(router_state)
        selected_route = routed.route_response
        steps.append(
            {
                "node": "router_node",
                "status": "completed",
                "summary": f"Routed request to {selected_route.upper()} Analyst",
            }
        )
    else:
        selected_route = normalized_mode
        steps.append(
            {
                "node": "manual_route",
                "status": "completed",
                "summary": f"Direct mode selected: {selected_route.upper()} Analyst",
            }
        )

    if selected_route == "sql":
        result = _run_sql_with_trace(query, steps)
    else:
        result = _run_etl_with_trace(query, steps)

    result["duration_ms"] = int((time.perf_counter() - start) * 1000)
    result["mode"] = normalized_mode
    return result
