import logging

from langgraph.graph import END, START, StateGraph

from graph.nodes import (
    classify_text_node,
    extract_news_node,
    fallback_agent_node,
    qa_agent_node,
    save_excel_node,
    summary_node,
)
from graph.router import router_function
from graph.state import AgentState

logger = logging.getLogger(__name__)


def build_workflow():
    builder = StateGraph(AgentState)

    # Register nodes
    builder.add_node("classify_text", classify_text_node)
    builder.add_node("extract_news", extract_news_node)
    builder.add_node("summary", summary_node)
    builder.add_node("save_excel", save_excel_node)
    builder.add_node("qa_agent", qa_agent_node)
    builder.add_node("fallback_agent", fallback_agent_node)

    # START -> classify_text
    builder.add_edge(START, "classify_text")

    # Conditional routing based on task type
    builder.add_conditional_edges(
        "classify_text",
        router_function,
        {
            "news": "extract_news",
            "event": "extract_news",
            "qa": "qa_agent",
            "unknown": "fallback_agent",
        },
    )

    # News/Event pipeline
    builder.add_edge("extract_news", "summary")
    builder.add_edge("summary", "save_excel")
    builder.add_edge("save_excel", END)

    # QA and Fallback go directly to END
    builder.add_edge("qa_agent", END)
    builder.add_edge("fallback_agent", END)

    compiled = builder.compile()
    logger.info("Workflow graph compiled successfully")
    return compiled
