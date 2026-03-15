from orchestrator.state import GraphState
from orchestrator.service_registry import service_registry
from utils.logger import logger

rag_agent = service_registry.rag_agent


async def rag_node(state: GraphState) -> dict:
    """
    Executes the RAG agent for document-based queries.

    Returns only updated fields to avoid LangGraph
    concurrent state update conflicts.
    """

    if not state.get("use_rag"):
        return {}

    document_id = state.get("document_id")

    if not document_id or document_id == "string":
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

        if result.get("status") == "success":
            updates["rag_answer"] = result.get("answer")
            updates["rag_sources"] = result.get("sources")

        else:
            updates["errors"] = [
                f"RAG error: {result.get('status')}"
            ]

        updates["agents_used"] = ["rag_agent"]

        updates["agent_outputs"] = {
            "rag_agent": result
        }

        updates["execution_trace"] = [{
            "agent": "rag_agent",
            "status": result.get("status"),
            "query_time": result.get("query_time")
        }]

        return updates

    except Exception as e:
        logger.error("[RagNode] Failure", exc_info=True)

        return {
            "errors": [str(e)]
        }