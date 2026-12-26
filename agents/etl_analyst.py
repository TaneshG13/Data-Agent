import os
import sys

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
)

from utils.llm_pick import pick_llm
from utils.etl_tools import ETLTools
from models.schema import ETLAgentSchema

from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
from langchain.tools import tool


# ------------------------------------ AGENT TOOLS ------------------------------------ #


@tool
def extract_load_tool(url: str, output_folder: str, format: str) -> str:
    """
    Extract data from an API and load it into the specified folder.

    Args:
        url: API endpoint.
        output_folder: Destination folder.
        format: Output format (csv, json, parquet).
    """
    etl_tools = ETLTools()

    return etl_tools.extract_load(url, output_folder, format)


@tool
def transform_load_tool(
    input_file_path: str,
    output_folder: str,
    output_format: str,
    user_question: str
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

    # High-level model for generating Pandas transformation code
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

    # Clean generated code
    pandas_code = response.strip()

    if pandas_code.startswith("```"):
        pandas_code = pandas_code.split("\n", 1)[-1]
        pandas_code = pandas_code.rsplit("```", 1)[0]

    if pandas_code.startswith("python"):
        pandas_code = pandas_code[len("python"):].strip()

    # Execute transformation code
    results = etl_tools.execute_code(pandas_code)

    return (
        f"Data transformation completed.\n"
        f"Output folder: {output_folder}\n"
        f"Output format: {output_format}\n\n"
        f"Pandas Code Executed:\n{pandas_code}\n\n"
        f"Execution Result:\n{results}"
    )


# ------------------------------------ TOOLKIT ------------------------------------ #


tools = [
    extract_load_tool,
    transform_load_tool
]

tools_by_name = {
    tool.name: tool for tool in tools
}


# Low-level model for agent orchestration and tool selection
llm = pick_llm("low")

llm_bind = llm.bind_tools(tools)


# ------------------------------------ AGENT GRAPH ------------------------------------ #


def llm_node(state: ETLAgentSchema):
    """
    Main agent responsible for understanding user requests
    and selecting the appropriate ETL tools.
    """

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

    response = llm_bind.invoke(prompt)

    state.messages = messages + [response]

    return state


def tool_node(state: ETLAgentSchema):
    """
    Executes the tools selected by the LLM.
    """

    tools_results = []

    tool_calls = state.messages[-1].tool_calls

    for tool_call in tool_calls:

        selected_tool = tools_by_name[tool_call['name']]

        observation = selected_tool.invoke(
            tool_call['args']
        )

        tools_results.append(
            ToolMessage(
                content=str(observation),
                tool_call_id=tool_call['id']
            )
        )

    state.messages = state.messages + tools_results

    return state


# ------------------------------------ ROUTING ------------------------------------ #


def is_tool_call(state: ETLAgentSchema):

    tool_calls = state.messages[-1].tool_calls

    if tool_calls:
        return "tool_node"

    return "end"


# ------------------------------------ GRAPH BUILDING ------------------------------------ #


etl_analyst_graph = StateGraph(ETLAgentSchema)

# Nodes
etl_analyst_graph.add_node("llm_node", llm_node)
etl_analyst_graph.add_node("tool_node", tool_node)

# Edges
etl_analyst_graph.add_edge(START, "llm_node")

etl_analyst_graph.add_conditional_edges(
    "llm_node",
    is_tool_call,
    {
        "tool_node": "tool_node",
        "end": END
    }
)

etl_analyst_graph.add_edge("tool_node", "llm_node")


# Compile Graph
etl_analyst = etl_analyst_graph.compile()


# ------------------------------------ MAIN EXECUTION ------------------------------------ #


if __name__ == "__main__":

    # Visualize graph
    from IPython.display import Image

    img = Image(
        etl_analyst.get_graph().draw_mermaid_png()
    )

    with open("etl_analyst_graph.png", "wb") as f:
        f.write(img.data)


    # Test extraction
    response = etl_analyst.invoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "I want to extract the data from the API endpoint "
                        "'https://pokeapi.co/api/v2/pokemon' and save it "
                        "to data/extract folder in csv format."
                    )
                )
            ]
        }
    )


    # Test transformation
    # response = etl_analyst.invoke(
    #     {
    #         "messages": [
    #             HumanMessage(
    #                 content='''
    #                 Transform the data stored in:
    #                 data/extract/extracted_data.csv
    #
    #                 Save the transformed data in:
    #                 data/transform
    #
    #                 Output format: csv
    #
    #                 Filter the data to show Bulbasaur Pokemon only.
    #                 '''
    #             )
    #         ]
    #     }
    # )


    print("\n========== ETL AGENT RESPONSE ==========\n")

    for message in response["messages"]:
        print(f"\n{message.__class__.__name__}:")
        print(message.content)

    print("\n========================================")
