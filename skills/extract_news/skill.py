from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate

from config import get_llm
from skills.base import BaseSkill

EXTRACT_SYSTEM_PROMPT = """You are a news information extractor. Extract structured information from the news text. Return a JSON object with:
- title: the news headline (string)
- keywords: relevant keywords (array of strings, 3-5 items)
- content: the main content / body (string, 2-3 sentences)
- time: any time or date mentioned (string, or empty string if not found)

Return ONLY valid JSON, no other text."""


class ExtractNewsSkill(BaseSkill):
    name = "extract_news"

    def execute(self, state):
        llm = get_llm(temperature=0.1)
        prompt = ChatPromptTemplate.from_messages([
            ("system", EXTRACT_SYSTEM_PROMPT),
            ("human", "{text}"),
        ])
        chain = prompt | llm | JsonOutputParser()
        result = chain.invoke({"text": state["input_text"]})
        return {"news_data": result}
