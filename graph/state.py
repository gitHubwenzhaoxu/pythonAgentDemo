from typing import TypedDict, List


class AgentState(TypedDict):
    input_text: str
    workflow_id: str
    task_type: str
    news_data: dict
    summary: str
    excel_path: str
    qa_answer: str
    fallback_response: str
    retry_count: int
    error: str
    current_node: str
    workflow_status: str
    output_json: dict
