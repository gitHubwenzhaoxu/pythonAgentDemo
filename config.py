import os
from dotenv import load_dotenv

load_dotenv()

LLM_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
LLM_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
LLM_MODEL_NAME = os.getenv("DEEPSEEK_MODEL_NAME", "deepseek-chat")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.7"))

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def get_llm(**kwargs):
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        api_key=kwargs.get("api_key", LLM_API_KEY),
        base_url=kwargs.get("base_url", LLM_BASE_URL),
        model=kwargs.get("model", LLM_MODEL_NAME),
        temperature=kwargs.get("temperature", LLM_TEMPERATURE),
    )
