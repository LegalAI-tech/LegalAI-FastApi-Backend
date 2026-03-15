from orchestrator.state import GraphState
from utils.logger import logger


async def workspace_context_node(state: GraphState) -> GraphState:
    """
    Prepares workspace context for agent reasoning.

    This node enables workspace-aware AI for lawyer users.
    Citizen users simply bypass this logic.
    """

    user_role = state.get("user_role")
    matter_id = state.get("matter_id")
    workspace_memory = state.get("workspace_memory")

    try:

        # Lawyer workspace logic
        if user_role in ["LAWYER", "FIRM_MEMBER"] and matter_id:

            logger.info(f"Workspace context detected for matter_id={matter_id}")

            if workspace_memory:

                logger.debug("Workspace memory injected into reasoning context")

            else:

                logger.warning(f"No workspace_memory found for matter_id={matter_id}")

        else:

            logger.debug("No workspace context (citizen user or general chat)")

    except Exception as e:

        logger.error(f"Workspace context node failed: {e}",exc_info=True)

        if state.get("errors") is None:
            state["errors"] = []

        state["errors"].append(str(e))

    return state