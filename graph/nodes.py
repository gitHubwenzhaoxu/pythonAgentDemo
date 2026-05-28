import logging
import time

from graph.state import AgentState
from graph.workflow_logger import add_log
from registry.skill_registry import SkillRegistry

logger = logging.getLogger(__name__)


def _execute_with_retry(skill_name: str, state: AgentState, max_retries: int = 3) -> dict:
    skill = SkillRegistry.get(skill_name)
    if not skill:
        raise ValueError(f"Skill '{skill_name}' not found in registry")

    last_error = None
    for attempt in range(max_retries):
        try:
            return skill.execute(state)
        except Exception as e:
            last_error = e
            logger.warning(f"Skill '{skill_name}' attempt {attempt + 1}/{max_retries} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(1)

    raise last_error


def _make_node(skill_name: str):
    def node(state: AgentState) -> dict:
        workflow_id = state.get("workflow_id", "")
        add_log(workflow_id, skill_name, f"Starting...")

        try:
            result = _execute_with_retry(skill_name, state)
            result["current_node"] = skill_name
            result["workflow_status"] = "running"
            add_log(workflow_id, skill_name, "Completed")
            return result
        except Exception as e:
            logger.error(f"Node '{skill_name}' failed: {e}")
            add_log(workflow_id, skill_name, f"Failed: {e}", level="error")
            return {
                "error": str(e),
                "workflow_status": "failed",
                "current_node": skill_name,
            }

    return node


classify_text_node = _make_node("classify_text")
extract_news_node = _make_node("extract_news")
summary_node = _make_node("summary")
save_excel_node = _make_node("save_excel")
qa_agent_node = _make_node("qa_agent")
fallback_agent_node = _make_node("fallback_agent")
