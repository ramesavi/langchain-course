import os

from dotenv import load_dotenv
from langchain_classic.agents import AgentExecutor
from langchain_classic.agents.react.agent import create_react_agent
from langchain_core.output_parsers.pydantic import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langsmith import Client

from prompt import REACT_PROMPT_WITH_FORMAT_INSTRUCTIONS
from schemas import AgentResult

load_dotenv()

client = Client()
tools = [TavilySearch()]
llm = ChatOpenAI(
    base_url=os.environ.get("OPENAI_API_BASE_URL"),
    model="aws:anthropic.claude-opus-4-5-20251101-v1:0",
)
# react_prompt = hub.pull("hwchase17/react")
# react_prompt = client.pull_prompt("hwchase1/react")

output_parser = PydanticOutputParser(pydantic_object=AgentResult)
react_prompt = PromptTemplate(
    template=REACT_PROMPT_WITH_FORMAT_INSTRUCTIONS,
    input_variables=["tools", "input", "agent_scratchpad", "tool_names"],
).partial(format_instructions=output_parser.get_format_instructions)

agent = create_react_agent(llm=llm, tools=tools, prompt=react_prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
extract_output = RunnableLambda(lambda x: x["output"])
parse_output = RunnableLambda(lambda x: output_parser.parse(x))
chain = agent_executor | extract_output | parse_output


def main():
    print("Hello from langchain-course!")
    result = chain.invoke(
        input={
            "input": "search for 3 job postings for an ai engineer using langchain in the bay area on linked and list their details"
        }
    )
    print(result)


if __name__ == "__main__":
    main()
