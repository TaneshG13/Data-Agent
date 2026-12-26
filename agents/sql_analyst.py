import os
import sys

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
)

from utils.llm_pick import pick_llm
from utils.database import DatabaseUtil
from models.schema import AgentSchema, JudgeSchema

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import StateGraph, START, END


# -------------------------------------- AI Agent Code --------------------------------------


def curate_ques(state: AgentSchema) -> AgentSchema:

    user_question = state.user_question

    llm = pick_llm("low")

    response = llm.invoke(
        f"Curate the following question: {user_question}"
    ).content

    state.curated_ques = response

    state.messages = state.messages + [
        HumanMessage(content=response)
    ]

    return state


def prompt_query_context(state: AgentSchema) -> AgentSchema:

    curated_question = state.curated_ques

    conn_details = {
        "host": os.environ['host'],
        "port": os.environ['port'],
        "user": os.environ['user'],
        "password": os.environ['password'],
        "dbname": os.environ['database']
    }

    obj = DatabaseUtil(conn_details)

    schema_info = obj.schema_details("public")

    prompt = f"""
    You are an SQL analyst agent. Your task is to convert the user's natural language
    query into Postgres SQL query that can be executed on the database.

    You are provided with the user's original query and the schema details of the
    database, including table names, column names, data types, and sample data.

    Unless the user explicitly asks for a specific number of rows,
    always limit the output to 10 rows.

    Generate only the SQL query without any explanation or additional text.

    User's Original Query:
    {curated_question}

    Database Schema Details:
    {schema_info}
    """

    state.prompt_query_context = prompt

    return state


# -------------------------------------- Generate SQL Node --------------------------------------


def generate_sql(state: AgentSchema) -> AgentSchema:

    prompt = state.prompt_query_context

    llm = pick_llm("high")

    generated_sql_query = llm.invoke(prompt).content

    state.generated_sql_query = generated_sql_query

    return state


# -------------------------------------- SQL Safety Judge Node --------------------------------------


def is_safe_sql(state: AgentSchema) -> AgentSchema:

    sql_query = state.generated_sql_query

    llm = pick_llm("high")

    llm_judge = llm.with_structured_output(JudgeSchema)

    prompt = f"""
    You are an SQL Judge responsible for database security.

    Determine whether the following SQL query is safe to execute.

    The query must only retrieve data and must not modify the database.

    Unsafe operations include:
    INSERT, UPDATE, DELETE, DROP, ALTER, TRUNCATE, CREATE,
    or any other command that modifies database content or structure.

    If the query is safe, respond with 'Yes'.
    Otherwise, respond with 'No'.

    Provide comments explaining your decision.

    SQL Query:
    {sql_query}
    """

    response = llm_judge.invoke(prompt).model_dump()

    state.is_safe = response['answer']
    state.comments = response['comments']

    return state


# -------------------------------------- Canceled SQL Node --------------------------------------


def canceled_sql(state: AgentSchema) -> AgentSchema:

    comments = state.comments

    state.final_answer = (
        f"The generated SQL query was deemed unsafe to execute. "
        f"Reason: {comments}. "
        f"Therefore, the SQL query will not be executed."
    )

    state.messages = state.messages + [
        AIMessage(content=state.final_answer)
    ]

    return state


# -------------------------------------- Execute SQL Node --------------------------------------


def execute_sql(state: AgentSchema) -> AgentSchema:

    sql_query = state.generated_sql_query

    conn_details = {
        "host": os.environ['host'],
        "port": os.environ['port'],
        "user": os.environ['user'],
        "password": os.environ['password'],
        "dbname": os.environ['database']
    }

    obj = DatabaseUtil(conn_details)

    execution_result = obj.execute_sql(sql_query)

    state.sql_query_execution_result = execution_result

    return state


# -------------------------------------- Final Answer Node --------------------------------------


def represent_final_answer(state: AgentSchema) -> AgentSchema:

    execution_result = state.sql_query_execution_result
    curated_question = state.curated_ques

    llm = pick_llm("low")

    prompt = f"""
    You are an SQL analyst agent.

    Your task is to provide a final answer based on the SQL execution
    result and the user's original question.

    Your answer should be:
    - Concise
    - Clear
    - User-friendly
    - Directly relevant to the question

    Avoid including SQL code or technical details.

    If the execution result is empty or does not provide a clear answer,
    explain this to the user.

    Execution Result:
    {execution_result}

    User's Original Question:
    {curated_question}
    """

    llm_response = llm.invoke(prompt).content

    state.final_answer = llm_response

    state.messages = state.messages + [
        AIMessage(content=llm_response)
    ]

    return state


# -------------------------------------- Graph Building --------------------------------------


sql_agent_graph = StateGraph(AgentSchema)


# Nodes
sql_agent_graph.add_node("curate_ques", curate_ques)
sql_agent_graph.add_node("prompt_query_context", prompt_query_context)
sql_agent_graph.add_node("generate_sql", generate_sql)
sql_agent_graph.add_node("is_safe_sql", is_safe_sql)
sql_agent_graph.add_node("canceled_sql", canceled_sql)
sql_agent_graph.add_node("execute_sql", execute_sql)
sql_agent_graph.add_node("represent_final_answer", represent_final_answer)


# Edges
sql_agent_graph.add_edge(START, "curate_ques")

sql_agent_graph.add_edge(
    "curate_ques",
    "prompt_query_context"
)

sql_agent_graph.add_edge(
    "prompt_query_context",
    "generate_sql"
)

sql_agent_graph.add_edge(
    "generate_sql",
    "is_safe_sql"
)


# Conditional Edge
def is_safe_sql_edge(state: AgentSchema) -> str:

    is_safe = state.is_safe

    if is_safe.lower() == "yes":
        return "execute_sql"

    else:
        return "canceled_sql"


sql_agent_graph.add_conditional_edges(
    "is_safe_sql",
    is_safe_sql_edge,
    {
        "execute_sql": "execute_sql",
        "canceled_sql": "canceled_sql"
    }
)


# Remaining Edges
sql_agent_graph.add_edge("canceled_sql", END)

sql_agent_graph.add_edge(
    "execute_sql",
    "represent_final_answer"
)

sql_agent_graph.add_edge(
    "represent_final_answer",
    END
)


# Compile Graph
sql_analyst = sql_agent_graph.compile()


# -------------------------------------- Main Execution --------------------------------------


if __name__ == "__main__":

    from IPython.display import Image

    img = Image(sql_analyst.get_graph().draw_mermaid_png())

    with open("sql_analyst_graph.png", "wb") as f:
        f.write(img.data)


    input_schema = {
        "messages": [],
        "user_question": (
            "What are the different types of Payment Methods "
            "we have in our database?"
        ),
        "curated_ques": "",
        "prompt_query_context": "",
        "generated_sql_query": "",
        "is_safe": "No",
        "comments": "",
        "sql_query_execution_result": "",
        "final_answer": ""
    }


    # Execute Graph
    sql_analyst_response = sql_analyst.invoke(input_schema)


    print("\nFINAL MESSAGES")
    print(sql_analyst_response['messages'])

    print("\n********************************")

    print("GENERATED SQL QUERY")
    print(sql_analyst_response['generated_sql_query'])

    print("\n********************************")

    print("SQL EXECUTION RESULT")
    print(sql_analyst_response['sql_query_execution_result'])

    print("\n********************************")

    print("PROMPT QUERY CONTEXT")
    print(sql_analyst_response['prompt_query_context'])

    print("\n********************************")

    print("FINAL ANSWER")
    print(sql_analyst_response['final_answer'])
