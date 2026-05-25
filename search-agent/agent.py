import os
from typing import Literal

# pyrefly: ignore [missing-import]
from tavily import TavilyClient
# pyrefly: ignore [missing-import]
from deepagents import create_deep_agent
# pyrefly: ignore [missing-import]
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

tavily_client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])


def internet_search(
    query: str,
    max_results: int = 5,
    topic: Literal["general", "news", "finance"] = "general",
    include_raw_content: bool = False,
):
    """Run a web search"""
    return tavily_client.search(
        query,
        max_results=max_results,
        include_raw_content=include_raw_content,
        topic=topic,
    )


def main():

    research_instructions = """You are an expert researcher. Your job is to conduct thorough research and then write a polished report.

You have access to an internet search tool as your primary means of gathering information.

## `internet_search`

Use this to run an internet search for a given query. You can specify the max number of results to return, the topic, and whether raw content should be included.

## Response Format

When you have gathered sufficient information, present your findings as a clear, well-structured, and polished report. Start your response with the heading "Research Report: " followed by the topic of your research.
"""

    agent = create_deep_agent(
        model="google_genai:gemini-2.5-flash",
        tools=[internet_search],
        system_prompt=research_instructions,
    )

    result = agent.invoke(
        {"messages": [{"role": "user", "content": "What is Quantum Physics?"}]}
    )

    # Print the agent's response
    content = result["messages"][-1].content
    if isinstance(content, list):
        print(content[0].get("text", content[0]))
    else:
        print(content)


if __name__ == "__main__":
    main()