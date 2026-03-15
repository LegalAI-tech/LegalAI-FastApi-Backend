from orchestrator.state import GraphState
from orchestrator.service_registry import service_registry
from utils.logger import logger


chat_agent = service_registry.general_chat_agent


async def chat_node(state: GraphState) -> GraphState:
    """
    Executes the GeneralChatAgent when chat intent is enabled.
    """

    if not state.get("use_chat"):
        return state

    try:

        logger.info("[ChatNode] Executing general chat agent")

        query = state.get("translated_query") or state.get("query")

        result = await chat_agent.run({
            "query": query,
            "history": state.get("history"),
            "previous_summary": state.get("previous_summary")
        })

        if result["status"] == "success":

            state["chat_response"] = result.get("response")

            if result.get("updated_summary"):
                state["updated_summary"] = result.get("updated_summary")

        else:

            state.setdefault("errors", []).append(result.get("error"))

        
        # Observability
        state.setdefault("agents_used", []).append("general_chat_agent")

        state.setdefault("agent_outputs", {})["general_chat_agent"] = result

        state.setdefault("execution_trace", []).append({
            "agent": "general_chat_agent",
            "status": result.get("status")
        })

        return state

    except Exception as e:

        logger.error("[ChatNode] Failure", exc_info=True)

        state.setdefault("errors", []).append(str(e))

        return state