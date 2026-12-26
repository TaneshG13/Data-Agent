"""Top-level LangGraph Router Agent dispatching requests to SQL Analyst or ETL Analyst."""

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from data_agent.agents.etl_analyst import etl_analyst
from data_agent.agents.sql_analyst import sql_analyst
from data_agent.schemas.agent_state import DataAgentSchema, RouterSchema
from data_agent.tools.llm import pick_llm

_llm = pick_llm("low")
_llm_router = _llm.with_structured_output(RouterSchema)


def router_node(state: DataAgentSchema) -> DataAgentSchema:
    """Classify the user's request into SQL analytics or ETL operations."""
    message = state.messages[-1].content
    prompt = f"""
    You are an intelligent Data Engineering Agent Router.

    Your task is to classify the user's request into one of two categories:

    1. sql:
       Use this route when the user wants to:
       - Query database records.
       - Retrieve information from a database.
       - Analyze existing database data.
       - Filter, aggregate, or summarize database records.

    2. etl:
       Use this route when the user wants to:
       - Extract data from APIs or external sources.
       - Load data into files or storage.
       - Transform existing datasets.
       - Perform ETL operations.
       - Extract and transform data.

    Return the appropriate category only through the
    structured output schema.

    User Request:
    {message}
    """
    route_response_dict = _llm_router.invoke(prompt).model_dump()
    route_response = route_response_dict["answer"].lower().strip()
    if route_response not in {"sql", "etl"}:
        raise ValueError(f"Invalid route response: {route_response}")

    state.route_response = route_response
    return state


def etl_node(state: DataAgentSchema) -> DataAgentSchema:
    """Forward the user's request to the ETL Analyst agent."""
    message = state.messages[-1].content
    response = etl_analyst.invoke({"messages": [HumanMessage(content=message)]})
    final_message = response["messages"][-1]
    state.messages = state.messages + [AIMessage(content=final_message.content)]
    return state


def sql_node(state: DataAgentSchema) -> DataAgentSchema:
    """Forward the user's request to the SQL Analyst agent."""
    message = state.messages[-1].content
    input_schema = {
        "messages": [],
        "user_question": message,
        "curated_ques": "",
        "prompt_query_context": "",
        "generated_sql_query": "",
        "is_safe": "No",
        "comments": "",
        "sql_query_execution_result": "",
        "final_answer": "",
    }
    response = sql_analyst.invoke(input_schema)
    state.messages = state.messages + [AIMessage(content=response["final_answer"])]
    return state


def route_edge(state: DataAgentSchema) -> str:
    if state.route_response == "sql":
        return "sql_node"
    if state.route_response == "etl":
        return "etl_node"
    raise ValueError(f"Invalid route response: {state.route_response}")


data_agent_graph = StateGraph(DataAgentSchema)
data_agent_graph.add_node("router_node", router_node)
data_agent_graph.add_node("etl_node", etl_node)
data_agent_graph.add_node("sql_node", sql_node)
data_agent_graph.add_edge(START, "router_node")
data_agent_graph.add_conditional_edges(
    "router_node",
    route_edge,
    {"sql_node": "sql_node", "etl_node": "etl_node"},
)
data_agent_graph.add_edge("sql_node", END)
data_agent_graph.add_edge("etl_node", END)

data_agent = data_agent_graph.compile()
