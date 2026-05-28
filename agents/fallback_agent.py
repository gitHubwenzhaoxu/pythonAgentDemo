from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from config import get_llm
from skills.base import BaseAgent

FALLBACK_SYSTEM_PROMPT = """You are a helpful assistant. The user's request doesn't match standard categories (news, event, or qa).
Respond helpfully and try to assist with their request. If you cannot help, politely explain what kinds of inputs you can process."""


class FallbackAgent(BaseAgent):
    name = "fallback_agent"

    def execute(self, state):
        llm = get_llm(temperature=0.5)
        prompt = ChatPromptTemplate.from_messages([
            ("system", FALLBACK_SYSTEM_PROMPT),
            ("human", "{text}"),
        ])
        chain = prompt | llm | StrOutputParser()
        result = chain.invoke({"text": state["input_text"]})

        return {
            "fallback_response": result,
            "output_json": {
                "type": "fallback",
                "response": result,
            },
        }
