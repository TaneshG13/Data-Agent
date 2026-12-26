"""ReAct-style LangGraph ETL Analyst agent for API extraction and Pandas transformations."""

from langchain.tools import tool
from langchain_core.messages import ToolMessage
from langgraph.graph import END, START, StateGraph

from data_agent.schemas.agent_state import ETLAgentSchema
from data_agent.tools.etl import ETLTools
from data_agent.tools.llm import pick_llm


@tool
def extract_load_tool(url: str, output_folder: str, format: str) -> str:
    """
    Extract data from an API and load it into the specified folder.

    Args:
        url: API endpoint.
        output_folder: Destination folder.
        format: Output format (csv, json, parquet).
    """
    return ETLTools().extract_load(url, output_folder, format)


@tool
def transform_load_tool(
    input_file_path: str,
    output_folder: str,
    output_format: str,
    user_question: str,
) -> str:
    """
    Transform data using Pandas and save it in the desired format.

    Args:
        input_file_path: Source file path.
        output_folder: Destination folder.
        output_format: Output format (csv, json, parquet).
        user_question: Required transformation instructions.
    """
    etl_tools = ETLTools()
    top_3_rows = etl_tools.transform_load_context(input_file_path)

    llm = pick_llm("high")
    prompt = f"""
    You are a Python Data Analyst who uses Pandas to analyze data.

    Your task is to generate ONLY executable Pandas Python code
    to transform the dataset according to the user's requirements.

    Requirements:
    1. Read the input file: {input_file_path}
    2. Create a Pandas DataFrame.
    3. Perform the requested transformations.
    4. Save the transformed dataset to: {output_folder}
    5. Save it in this format: {output_format}

    Do not provide explanations or Markdown code blocks.
    Return only executable Python code.

    User's Question:
    {user_question}

    Data Context:
    {top_3_rows}
    """

    response = llm.invoke(prompt).content
    pandas_code = response.strip()

    if pandas_code.startswith("```"):
        pandas_code = pandas_code.split("\n", 1)[-1]
        pandas_code = pandas_code.rsplit("```", 1)[0]
    if pandas_code.startswith("python"):
        pandas_code = pandas_code[len("python") :].strip()

    results = etl_tools.execute_code(pandas_code)
    return (
        f"Data transformation completed.\n"
        f"Output folder: {output_folder}\n"
        f"Output format: {output_format}\n\n"
        f"Pandas Code Executed:\n{pandas_code}\n\n"
        f"Execution Result:\n{results}"
    )


tools = [extract_load_tool, transform_load_tool]
tools_by_name = {tool_item.name: tool_item for tool_item in tools}

_llm = pick_llm("low")
_llm_bind = _llm.bind_tools(tools)


def llm_node(state: ETLAgentSchema):
    """Select and invoke ETL tools based on user requirements."""
    messages = state.messages
    prompt = f"""
    You are a Python Data Engineering Agent.

    You have access to the following ETL tools:

    1. extract_load_tool:
       Extract data from an API and load it into a destination folder.

    2. transform_load_tool:
       Transform existing datasets using Pandas and save the result.

    Your responsibilities:
    - Understand the user's ETL requirements.
    - Select the appropriate tool.
    - Provide all required tool arguments.
    - Execute the requested ETL operations through tools.
    - Inform the user when the operation is completed.

    If the user requests extraction, use extract_load_tool.

    If the user requests transformation, use transform_load_tool.

    If the user requests both extraction and transformation,
    execute the extraction first and then the transformation
    using the extracted file path.

    Do not claim that an operation succeeded unless the tool
    confirms successful execution.

    Chat History:
    {messages}
    """
    response = _llm_bind.invoke(prompt)
    state.messages = messages + [response]
    return state


def tool_node(state: ETLAgentSchema):
    """Execute tools selected by the LLM."""
    tools_results = []
    tool_calls = state.messages[-1].tool_calls

    for tool_call in tool_calls:
        selected_tool = tools_by_name[tool_call["name"]]
        observation = selected_tool.invoke(tool_call["args"])
        tools_results.append(
            ToolMessage(
                content=str(observation),
                tool_call_id=tool_call["id"],
            )
        )

    state.messages = state.messages + tools_results
    return state


def is_tool_call(state: ETLAgentSchema) -> str:
    return "tool_node" if state.messages[-1].tool_calls else "end"


etl_analyst_graph = StateGraph(ETLAgentSchema)
etl_analyst_graph.add_node("llm_node", llm_node)
etl_analyst_graph.add_node("tool_node", tool_node)
etl_analyst_graph.add_edge(START, "llm_node")
etl_analyst_graph.add_conditional_edges(
    "llm_node",
    is_tool_call,
    {"tool_node": "tool_node", "end": END},
)
etl_analyst_graph.add_edge("tool_node", "llm_node")

etl_analyst = etl_analyst_graph.compile()
