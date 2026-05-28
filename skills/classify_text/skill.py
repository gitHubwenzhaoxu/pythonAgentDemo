from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from config import get_llm
from skills.base import BaseSkill

CLASSIFY_SYSTEM_PROMPT = """You are a precise text classifier. Analyze the text and classify it into exactly one category: news, event, qa, or unknown.

- news: Reports current events, journalism, breaking stories, factual reporting
- event: Scheduled occurrences, happenings, gatherings, meetings, conferences
- qa: Questions, requests for information, inquiries, help requests
- unknown: Anything that doesn't fit the above categories

Return ONLY the category name in lowercase, nothing else."""


class ClassifyTextSkill(BaseSkill):
    name = "classify_text"

    def execute(self, state):
        llm = get_llm(temperature=0.1)
        prompt = ChatPromptTemplate.from_messages([
            ("system", CLASSIFY_SYSTEM_PROMPT),
            ("human", "{text}"),
        ])
        chain = prompt | llm | StrOutputParser()
        result = chain.invoke({"text": state["input_text"]})

        task_type = result.strip().lower()
        valid = {"news", "event", "qa", "unknown"}
        return {"task_type": task_type if task_type in valid else "unknown"}
