from orchestrator.state import GraphState


def is_executed(state: GraphState, node_name: str) -> bool:
    return node_name in (state.get("executed_nodes") or set())
