"""DeepSeek LLM selection factory."""

from langchain_openai import ChatOpenAI

from data_agent.config import get_settings


def pick_llm(level: str) -> ChatOpenAI:
    """
    Select a DeepSeek model based on task complexity.

    low  -> DeepSeek Flash (routing, curation, summarization)
    high -> DeepSeek V4 Pro (SQL generation, safety judging, Pandas codegen)
    """
    settings = get_settings()
    models = {
        "low": settings.low_model,
        "high": settings.high_model,
    }

    normalized = level.lower()
    if normalized not in models:
        raise ValueError(f"Unsupported level: {level}. Choose 'low' or 'high'.")

    return ChatOpenAI(
        model=models[normalized],
        temperature=0,
        api_key=settings.deepseek_api_key,
        base_url=settings.deepseek_base_url,
    )
