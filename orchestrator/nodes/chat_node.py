from orchestrator.state import GraphState
from orchestrator.service_registry import service_registry
from utils.logger import logger

chat_agent = service_registry.general_chat_agent


async def chat_node(state: GraphState) -> dict:
    """
    Executes the GeneralChatAgent when chat intent is enabled.

    Returns only updated fields for safe LangGraph state merging.
    """

    if not state.get("use_chat"):
        return {}

    try:
        logger.info("[ChatNode] Executing general chat agent")

        query = state.get("translated_query") or state.get("query")

        result = await chat_agent.run({
            "query": query,
            "history": state.get("history"),
            "previous_summary": state.get("previous_summary")
        })

        updates = {}

        if result["status"] == "success":
            updates["chat_response"] = result.get("response")

            if result.get("updated_summary"):
                updates["updated_summary"] = result.get("updated_summary")

        else:
            updates["errors"] = [result.get("error")]

        updates["agents_used"] = ["general_chat_agent"]

        updates["agent_outputs"] = {
            "general_chat_agent": result
        }

        updates["execution_trace"] = [{
            "agent": "general_chat_agent",
            "status": result.get("status")
        }]

        return updates

    except Exception as e:
        logger.error("[ChatNode] Failure", exc_info=True)

        return {
            "errors": [str(e)]
        }