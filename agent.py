from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import os

load_dotenv()

class Answer(BaseModel):
    """Answer provided by the agent"""

    answer: str = Field(description="The agent's response to the query")

@tool
def search_query(query: str) -> str:
    """
    Tool that searches over internet
    Args:
        query: The query to search for
    Returns:
        The search result
    """
    print(f"Searching for {query}")
    return "Tokyo weather is Gloomy"

model = ChatGroq(api_key=os.getenv("GROQ_API_KEY"), model="openai/gpt-oss-20b")
tools = [search_query]

# Step 1: Agent with tools only — handles tool calling to gather data
agent = create_agent(model=model, tools=tools)
raw_response = agent.invoke(
    {
        "messages": HumanMessage(
            content="What is the weather in tokyo?"
        )
    }
)

# Step 2: Wrap the agent's plain text response directly into the structured model
raw_text = raw_response["messages"][-1].content
response = Answer(answer=raw_text)

print(response)