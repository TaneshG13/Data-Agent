"""Data Agent: Multi-agent LangGraph SQL Analytics & ETL Orchestration platform."""

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for launching the Web UI or running a single agent query."""
    parser = argparse.ArgumentParser(
        prog="data-agent",
        description="Data Agent Studio CLI — launch the Web UI or run an agent query.",
    )
    parser.add_argument(
        "--ui",
        action="store_true",
        help="Start the Data Agent Studio FastAPI web server.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Web server bind host.")
    parser.add_argument("--port", type=int, default=8000, help="Web server bind port.")
    parser.add_argument("--reload", action="store_true", help="Enable Uvicorn auto-reload.")
    parser.add_argument("-q", "--query", type=str, help="Run a single natural-language query or ETL task.")
    parser.add_argument(
        "-m",
        "--mode",
        choices=["auto", "sql", "etl"],
        default="auto",
        help="Agent execution mode when using --query.",
    )
    parser.add_argument("--json", action="store_true", help="Emit full structured trace as JSON.")

    args = parser.parse_args(argv)

    if args.query:
        from data_agent.web.agent_runner import run_agent_pipeline

        result = run_agent_pipeline(args.query, mode=args.mode)
        if args.json:
            print(json.dumps(result, indent=2, default=str))
        else:
            print(f"[{result['route'].upper()} ANALYST | {result['duration_ms']} ms]")
            print(result["final_answer"])
        return 0

    # Default action (or explicit --ui): start Data Agent Studio
    import uvicorn

    uvicorn.run(
        "data_agent.web.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
