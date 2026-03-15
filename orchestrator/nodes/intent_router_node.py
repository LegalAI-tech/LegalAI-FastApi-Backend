from orchestrator.state import GraphState
from utils.logger import logger


async def intent_router_node(state: GraphState) -> GraphState:
    """
    Determine which agents should run based on query context.

    This node sets:
    - use_chat
    - use_rag
    - use_document_analysis
    - use_web
    """

    try:

        document_id = state.get("document_id")
        storage_url = state.get("storage_url")

        state["use_chat"] = False
        state["use_rag"] = False
        state["use_document_analysis"] = False
        state["use_web"] = False

        
        # DOCUMENT FLOW
        if document_id:

            logger.info("[IntentRouter] Document context detected")

            state["use_rag"] = True
            state["use_document_analysis"] = True

        
        # DEFAULT CHAT
        if not any([
            state["use_rag"],
            state["use_document_analysis"],
            state["use_web"]
        ]):

            logger.info("[IntentRouter] Default → chat")

            state["use_chat"] = True

        
        # Observability
        state.setdefault("execution_trace", []).append({
            "node": "intent_router",
            "use_chat": state["use_chat"],
            "use_rag": state["use_rag"],
            "use_document_analysis": state["use_document_analysis"],
            "use_web": state["use_web"]
        })

        return state

    except Exception as e:

        logger.error("[IntentRouter] Failure", exc_info=True)

        state.setdefault("errors", []).append(str(e))

        return state