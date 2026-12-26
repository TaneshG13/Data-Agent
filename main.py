
from agents.data_agent import data_agent
from langchain_core.messages import HumanMessage, AIMessage

if __name__ == "__main__":
    response = data_agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "Extract data from the API endpoint "
                        "'https://pokeapi.co/api/v2/pokemon' "
                        "and save it in the 'data/extract' folder "
                        "in CSV format."
                    )
                )
            ],
            "route_response": ""
        }
    )

    # Print the final assistant response
    for message in reversed(response["messages"]):
        if isinstance(message, AIMessage):
            print("\nData Agent Response:")
            print(message.content)
            break
