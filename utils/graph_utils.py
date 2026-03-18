def is_executed(state, node_name: str) -> bool:
    """
    Check if a node has already been executed.
    """
    return node_name in state.get("executed_nodes", [])


def mark_executed(state, node_name: str):
    """
    Mark a node as executed.
    """
    state.setdefault("executed_nodes", []).append(node_name)


def add_agent(state, agent_name: str):
    """
    Safely add agent to agents_used (no duplicates).
    """
    agents = state.setdefault("agents_used", [])
    if agent_name not in agents:
        agents.append(agent_name)


def add_trace(state, trace_obj: dict):
    """
    Safely add execution trace (avoid duplicates).
    """
    trace = state.setdefault("execution_trace", [])
    if trace_obj not in trace:
        trace.append(trace_obj)