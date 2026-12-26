"""7-node LangGraph SQL Analyst agent with schema introspection and LLM safety judge."""

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from data_agent.config import get_db_config_from_env
from data_agent.schemas.agent_state import AgentSchema, JudgeSchema
from data_agent.tools.database import DatabaseUtil
from data_agent.tools.llm import pick_llm


def _clean_sql_output(raw_sql: str) -> str:
    """Strip optional markdown code fences returned by an LLM."""
    cleaned = (raw_sql or "").strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        cleaned = cleaned.rsplit("```", 1)[0].strip()
    if cleaned.lower().startswith("sql\n"):
        cleaned = cleaned[4:].strip()
    return cleaned


def curate_ques(state: AgentSchema) -> AgentSchema:
    llm = pick_llm("low")
    response = llm.invoke(f"Curate the following question: {state.user_question}").content
    state.curated_ques = response
    state.messages = state.messages + [HumanMessage(content=response)]
    return state


def prompt_query_context(state: AgentSchema) -> AgentSchema:
    obj = DatabaseUtil(get_db_config_from_env())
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
    {state.curated_ques}

    Database Schema Details:
    {schema_info}
    """
    state.prompt_query_context = prompt
    return state


def generate_sql(state: AgentSchema) -> AgentSchema:
    llm = pick_llm("high")
    generated_sql_query = _clean_sql_output(llm.invoke(state.prompt_query_context).content)
    state.generated_sql_query = generated_sql_query
    return state


def is_safe_sql(state: AgentSchema) -> AgentSchema:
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
    {state.generated_sql_query}
    """
    response = llm_judge.invoke(prompt).model_dump()
    state.is_safe = response["answer"]
    state.comments = response["comments"]
    return state


def canceled_sql(state: AgentSchema) -> AgentSchema:
    state.final_answer = (
        f"The generated SQL query was deemed unsafe to execute. "
        f"Reason: {state.comments}. "
        f"Therefore, the SQL query will not be executed."
    )
    state.messages = state.messages + [AIMessage(content=state.final_answer)]
    return state


def execute_sql(state: AgentSchema) -> AgentSchema:
    obj = DatabaseUtil(get_db_config_from_env())
    execution_result = obj.execute_sql(state.generated_sql_query)
    state.sql_query_execution_result = execution_result or ""
    return state


def represent_final_answer(state: AgentSchema) -> AgentSchema:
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
    {state.sql_query_execution_result}

    User's Original Question:
    {state.curated_ques}
    """
    llm_response = llm.invoke(prompt).content
    state.final_answer = llm_response
    state.messages = state.messages + [AIMessage(content=llm_response)]
    return state


def is_safe_sql_edge(state: AgentSchema) -> str:
    return "execute_sql" if state.is_safe.lower() == "yes" else "canceled_sql"


sql_agent_graph = StateGraph(AgentSchema)
sql_agent_graph.add_node("curate_ques", curate_ques)
sql_agent_graph.add_node("prompt_query_context", prompt_query_context)
sql_agent_graph.add_node("generate_sql", generate_sql)
sql_agent_graph.add_node("is_safe_sql", is_safe_sql)
sql_agent_graph.add_node("canceled_sql", canceled_sql)
sql_agent_graph.add_node("execute_sql", execute_sql)
sql_agent_graph.add_node("represent_final_answer", represent_final_answer)

sql_agent_graph.add_edge(START, "curate_ques")
sql_agent_graph.add_edge("curate_ques", "prompt_query_context")
sql_agent_graph.add_edge("prompt_query_context", "generate_sql")
sql_agent_graph.add_edge("generate_sql", "is_safe_sql")
sql_agent_graph.add_conditional_edges(
    "is_safe_sql",
    is_safe_sql_edge,
    {"execute_sql": "execute_sql", "canceled_sql": "canceled_sql"},
)
sql_agent_graph.add_edge("canceled_sql", END)
sql_agent_graph.add_edge("execute_sql", "represent_final_answer")
sql_agent_graph.add_edge("represent_final_answer", END)

sql_analyst = sql_agent_graph.compile()
