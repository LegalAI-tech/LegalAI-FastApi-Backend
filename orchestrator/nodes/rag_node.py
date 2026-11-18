from orchestrator.state import GraphState
from orchestrator.service_registry import service_registry
from utils.logger import logger

from utils.graph_utils import is_executed
from utils.constants import RAG_NODE


rag_agent = service_registry.rag_agent


def _sanitize(value):
    if not value or str(value).strip().lower() == "string":
        return None
    return str(value).strip()


async def rag_node(state: GraphState) -> dict:

    NODE_NAME = RAG_NODE

    if not state.get("use_rag"):
        return {}

    if is_executed(state, NODE_NAME):
        return {
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "skipped",
                "reason": "already_executed"
            }]
        }

    document_id = _sanitize(state.get("document_id"))

    if not document_id:
        logger.warning("[RagNode] Skipping — invalid document_id")
        return {
            "executed_nodes": {NODE_NAME},
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "skipped",
                "reason": "invalid_document_id"
            }]
        }

    query = state.get("translated_query") or state.get("query")

    if not query:
        return {
            "executed_nodes": {NODE_NAME},
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "skipped",
                "reason": "empty_query"
            }]
        }

    try:

        logger.info("[RagNode] Executing RAG agent")

        result = await rag_agent.run({
            "query": query,
            "document_id": document_id,
            "tenant_id": state.get("tenant_id")
        })

        success = result.get("status") == "success"

        if success:

            return {
                "rag_answer": result.get("answer"),
                "rag_sources": result.get("sources"),
                "executed_nodes": {NODE_NAME},
                "agents_used": ["rag_agent"],
                "agent_outputs": {
                    "rag_agent": result
                },
                "execution_trace": [{
                    "node": NODE_NAME,
                    "status": "completed",
                    "query_time": result.get("query_time")
                }]
            }

        error_msg = result.get("answer") or f"RAG failed with status: {result.get('status')}"
        logger.warning(f"[RagNode] Agent failed: {error_msg}")

        return {
            "rag_answer": (
                "I couldn't retrieve relevant information from the document. "
                "Please try rephrasing your question."
            ),
            "executed_nodes": {NODE_NAME},
            "agents_used": ["rag_agent"],
            "agent_outputs": {
                "rag_agent": result
            },
            "errors": [f"RAG error: {error_msg}"],
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "fallback",
                "error": error_msg
            }]
        }

    except Exception as e:

        logger.error("[RagNode] Failure", exc_info=True)

        return {
            "rag_answer": "Something went wrong while processing your request.",
            "executed_nodes": {NODE_NAME},
            "agents_used": ["rag_agent"],
            "errors": [str(e)],
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "failed",
                "error": str(e)
            }]
        }