"""Export LangGraph Mermaid PNG diagrams into docs/assets/graphs/."""

from data_agent.agents import data_agent, etl_analyst, sql_analyst
from data_agent.config import GRAPHS_DIR


def export_all_graphs() -> None:
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    targets = {
        "data_agent_graph.png": data_agent,
        "sql_analyst_graph.png": sql_analyst,
        "etl_analyst_graph.png": etl_analyst,
    }
    for filename, compiled_graph in targets.items():
        png_bytes = compiled_graph.get_graph().draw_mermaid_png()
        out_path = GRAPHS_DIR / filename
        out_path.write_bytes(png_bytes)
        print(f"Exported {out_path}")


if __name__ == "__main__":
    export_all_graphs()
