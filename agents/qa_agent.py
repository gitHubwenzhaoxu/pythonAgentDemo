from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from config import get_llm
from skills.base import BaseAgent

QA_SYSTEM_PROMPT = """You are a knowledgeable QA assistant. Answer the question clearly and accurately.
If you don't know the answer, state that clearly. Keep responses concise and well-structured."""


class QAAgent(BaseAgent):
    name = "qa_agent"

    def execute(self, state):
        llm = get_llm(temperature=0.5)
        prompt = ChatPromptTemplate.from_messages([
            ("system", QA_SYSTEM_PROMPT),
            ("human", "{text}"),
        ])
        chain = prompt | llm | StrOutputParser()
        result = chain.invoke({"text": state["input_text"]})

        return {
            "qa_answer": result,
            "output_json": {
                "type": "qa",
                "question": state["input_text"],
                "answer": result,
            },
        }
