from orchestrator.state import GraphState
from orchestrator.service_registry import service_registry
from utils.logger import logger

from utils.graph_utils import is_executed, mark_executed
from utils.constants import CHAT_NODE


chat_agent = service_registry.general_chat_agent


async def chat_node(state: GraphState) -> dict:
    """
    Executes GeneralChatAgent safely.
    Returns partial updates (LangGraph-compatible).
    """

    NODE_NAME = CHAT_NODE

    if not state.get("use_chat"):
        return {}

    if is_executed(state, NODE_NAME):
        return {}

    mark_executed(state, NODE_NAME)

    try:
        logger.info("[ChatNode] Executing general chat agent")

        query = state.get("translated_query") or state.get("query")

        result = await chat_agent.run({
            "query": query,
            "history": state.get("history"),
            "previous_summary": state.get("previous_summary")
        })

        updates = {}

        
        # ✅ Handle success
        if result.get("status") == "success":

            updates["chat_response"] = result.get("response")

            if result.get("updated_summary"):
                updates["updated_summary"] = result.get("updated_summary")

        
        # Handle failure 
        else:

            error_msg = result.get("error", "Unknown error")

            logger.warning(f"[ChatNode] Agent failed: {error_msg}")

            updates["errors"] = [error_msg]

            # Fallback response 
            updates["chat_response"] = (
                "I'm currently facing high load. Please try again in a moment."
            )

        
        # Observability 
        updates.setdefault("agents_used", []).append("general_chat_agent")

        updates.setdefault("agent_outputs", {})["general_chat_agent"] = result

        updates.setdefault("execution_trace", []).append({
            "agent": "general_chat_agent",
            "status": result.get("status")
        })

        return updates

    except Exception as e:

        logger.error("[ChatNode] Failure", exc_info=True)

        return {
            "errors": [str(e)],
            "chat_response": "Something went wrong. Please try again."
        }