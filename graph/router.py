from graph.state import AgentState


def router_function(state: AgentState) -> str:
    """Route to next node based on task_type classification."""
    task_type = state.get("task_type", "unknown")
    valid_routes = {"news", "event", "qa", "unknown"}
    return task_type if task_type in valid_routes else "unknown"
