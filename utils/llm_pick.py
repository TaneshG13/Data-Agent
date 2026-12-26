from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os

load_dotenv()


def pick_llm(level: str):
    """
    Selects a DeepSeek model based on task complexity.

    low  -> DeepSeek Flash
    high -> DeepSeek V4 Pro
    """

    models = {
        "low": "deepseek-flash",
        "high": "deepseek-v4-pro"
    }

    level = level.lower()

    if level not in models:
        raise ValueError(
            f"Unsupported level: {level}. Choose 'low' or 'high'."
        )

    return ChatOpenAI(
        model=models[level],
        temperature=0,
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url="https://api.deepseek.com"
    )


if __name__ == "__main__":
    llm_obj = pick_llm("low")

    response = llm_obj.invoke(
        "What is the capital of France?"
    )

    print(response.content)
