from orchestrator.state import GraphState
from utils.logger import logger
from utils.graph_utils import is_executed
from utils.constants import WORKSPACE_CONTEXT_NODE


async def workspace_context_node(state: GraphState) -> dict:

    NODE_NAME = WORKSPACE_CONTEXT_NODE

    if is_executed(state, NODE_NAME):
        return {}

    try:

        user_role = state.get("user_role")
        matter_id = state.get("matter_id")
        workspace_memory = state.get("workspace_memory")

        updates = {}

        if user_role in {"LAWYER", "FIRM_MEMBER"} and matter_id:

            logger.info(
                f"[WorkspaceContextNode] Workspace detected for matter_id={matter_id}"
            )

            if workspace_memory:
                logger.debug("[WorkspaceContextNode] Workspace memory available")
            else:
                logger.warning(
                    f"[WorkspaceContextNode] No workspace_memory for matter_id={matter_id}"
                )

        else:
            logger.debug(
                "[WorkspaceContextNode] No workspace context (citizen/general)"
            )

        updates["executed_nodes"] = {NODE_NAME}

        updates["agents_used"] = ["workspace_context"]

        updates["execution_trace"] = [{
            "node": NODE_NAME,
            "status": "completed",
            "user_role": user_role,
            "has_workspace": bool(matter_id)
        }]

        return updates

    except Exception as e:

        logger.error("[WorkspaceContextNode] Failure", exc_info=True)

        return {
            "errors": [str(e)],
            "executed_nodes": {NODE_NAME},
            "agents_used": ["workspace_context"],
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "failed",
                "error": str(e)
            }]
        }