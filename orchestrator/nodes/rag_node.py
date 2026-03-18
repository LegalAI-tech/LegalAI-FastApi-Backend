from orchestrator.state import GraphState
from orchestrator.service_registry import service_registry
from utils.logger import logger

from utils.graph_utils import is_executed, mark_executed
from utils.constants import RAG_NODE


rag_agent = service_registry.rag_agent


async def rag_node(state: GraphState) -> dict:
    """
    Executes the RAG agent safely for document queries.
    Returns partial updates (LangGraph-compatible).
    """

    NODE_NAME = RAG_NODE

    if not state.get("use_rag"):
        return {}

    if is_executed(state, NODE_NAME):
        return {}

    mark_executed(state, NODE_NAME)

    document_id = state.get("document_id")

    if not document_id or document_id in ["", "string"]:
        logger.warning("[RagNode] Skipping — invalid document_id")
        return {}

    try:
        logger.info("[RagNode] Executing RAG agent")

        query = state.get("translated_query") or state.get("query")

        result = await rag_agent.run({
            "query": query,
            "document_id": document_id
        })

        updates = {}

        
        # Success
        if result.get("status") == "success":

            updates["rag_answer"] = result.get("answer")
            updates["rag_sources"] = result.get("sources")

        
        # Failure 
        else:

            error_msg = result.get("error", "RAG failed")

            logger.warning(f"[RagNode] Failed: {error_msg}")

            updates["errors"] = [f"RAG error: {error_msg}"]

            # Fallback response
            updates["rag_answer"] = (
                "I couldn't retrieve relevant information from the document. "
                "Please try rephrasing your question."
            )

        
        # Observability 
        updates.setdefault("agents_used", []).append("rag_agent")

        updates.setdefault("agent_outputs", {})["rag_agent"] = result

        updates.setdefault("execution_trace", []).append({
            "agent": "rag_agent",
            "status": result.get("status"),
            "query_time": result.get("query_time")
        })

        return updates

    except Exception as e:

        logger.error("[RagNode] Failure", exc_info=True)

        return {
            "errors": [str(e)],
            "rag_answer": "Something went wrong while processing your request."
        }