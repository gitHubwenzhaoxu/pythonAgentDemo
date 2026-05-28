from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from config import get_llm
from skills.base import BaseSkill

SUMMARY_SYSTEM_PROMPT = """You are a professional text summarizer. Generate a concise, informative summary (2-3 sentences) of the following text. Focus on key points, main ideas, and important details. Be objective and factual."""


class SummarySkill(BaseSkill):
    name = "summary"

    def execute(self, state):
        llm = get_llm(temperature=0.3)
        news_data = state.get("news_data", {})
        text = news_data.get("content") or state["input_text"]

        prompt = ChatPromptTemplate.from_messages([
            ("system", SUMMARY_SYSTEM_PROMPT),
            ("human", "{text}"),
        ])
        chain = prompt | llm | StrOutputParser()
        result = chain.invoke({"text": text})
        return {"summary": result}
