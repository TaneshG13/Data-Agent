import os
import sys

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
)

from agents import sql_analyst
from agents.etl_analyst import etl_analyst
from agents.sql_analyst import sql_analyst

from utils.llm_pick import pick_llm
from models.schema import RouterSchema, DataAgentSchema

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import StateGraph, START, END


# -------------------------------- ROUTER LLM -------------------------------- #

# Low-effort DeepSeek Flash model for routing
llm = pick_llm("low")

llm_router = llm.with_structured_output(RouterSchema)


# -------------------------------- DATA AGENT GRAPH -------------------------------- #


def router_node(state: DataAgentSchema):
    """
    Determines whether the user's request requires SQL or ETL operations.
    """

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

    route_response_dict = llm_router.invoke(prompt).model_dump()

    route_response = route_response_dict['answer'].lower().strip()

    if route_response not in ["sql", "etl"]:
        raise ValueError(
            f"Invalid route response: {route_response}"
        )

    state.route_response = route_response

    return state


# -------------------------------- ETL NODE -------------------------------- #


def etl_node(state: DataAgentSchema):
    """
    Passes the user's request to the ETL Analyst Agent.
    """

    message = state.messages[-1].content

    response = etl_analyst.invoke(
        {
            "messages": [
                HumanMessage(content=message)
            ]
        }
    )

    # Extract the final response from the ETL agent
    final_message = response["messages"][-1]

    state.messages = state.messages + [
        AIMessage(content=final_message.content)
    ]

    return state


# -------------------------------- SQL NODE -------------------------------- #


def sql_node(state: DataAgentSchema):
    """
    Passes the user's request to the SQL Analyst Agent.
    """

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
        "final_answer": ""
    }

    response = sql_analyst.invoke(input_schema)

    # Extract the final answer instead of appending
    # the entire agent state dictionary
    final_answer = response["final_answer"]

    state.messages = state.messages + [
        AIMessage(content=final_answer)
    ]

    return state


# -------------------------------- GRAPH BUILDING -------------------------------- #


data_agent_graph = StateGraph(DataAgentSchema)


# Nodes
data_agent_graph.add_node("router_node", router_node)
data_agent_graph.add_node("etl_node", etl_node)
data_agent_graph.add_node("sql_node", sql_node)


# Initial Edge
data_agent_graph.add_edge(START, "router_node")


# -------------------------------- ROUTING -------------------------------- #


def route_edge(state: DataAgentSchema) -> str:

    if state.route_response == "sql":
        return "sql_node"

    elif state.route_response == "etl":
        return "etl_node"

    else:
        raise ValueError(
            f"Invalid route response: {state.route_response}"
        )


data_agent_graph.add_conditional_edges(
    "router_node",
    route_edge,
    {
        "sql_node": "sql_node",
        "etl_node": "etl_node"
    }
)


# Final Edges
data_agent_graph.add_edge("sql_node", END)
data_agent_graph.add_edge("etl_node", END)


# -------------------------------- COMPILE GRAPH -------------------------------- #


data_agent = data_agent_graph.compile()


# -------------------------------- VISUALIZE GRAPH -------------------------------- #


if __name__ == "__main__":

    from IPython.display import Image

    img = Image(data_agent.get_graph().draw_mermaid_png())

    with open("data_agent_graph.png", "wb") as f:
        f.write(img.data)


    # -------------------------------- TEST EXECUTION -------------------------------- #

    user_query = (
        "I want to extract the data from the API endpoint "
        "'https://pokeapi.co/api/v2/pokemon' and save it "
        "to data/extract folder in CSV format."
    )

    response = data_agent.invoke(
        {
            "messages": [
                HumanMessage(content=user_query)
            ],
            "route_response": ""
        }
    )

    print("\n========== DATA AGENT RESPONSE ==========\n")

    print("Selected Route:", response["route_response"])

    print("\nFinal Answer:")

    print(response["messages"][-1].content)

    print("\n=========================================")
