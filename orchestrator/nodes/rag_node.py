from orchestrator.state import GraphState
from orchestrator.service_registry import service_registry
from utils.logger import logger


rag_agent = service_registry.rag_agent


async def rag_node(state: GraphState) -> GraphState:
    """
    Executes the RAG agent for document-based queries.
    """

    if not state.get("use_rag"):
        return state

    document_id = state.get("document_id")

    if not document_id:
        logger.warning("[RagNode] Skipping — no document_id")
        return state

    try:

        logger.info("[RagNode] Executing RAG agent")

        query = state.get("translated_query") or state.get("query")

        result = await rag_agent.run({
            "query": query,
            "document_id": document_id
        })

        if result.get("status") == "success":

            state["rag_answer"] = result.get("answer")
            state["rag_sources"] = result.get("sources")

        else:

            state.setdefault("errors", []).append(
                f"RAG error: {result.get('status')}"
            )

        
        # Observability
        state.setdefault("agents_used", []).append("rag_agent")

        state.setdefault("agent_outputs", {})["rag_agent"] = result

        state.setdefault("execution_trace", []).append({
            "agent": "rag_agent",
            "status": result.get("status"),
            "query_time": result.get("query_time")
        })

        return state

    except Exception as e:

        logger.error("[RagNode] Failure", exc_info=True)

        state.setdefault("errors", []).append(str(e))

        return state