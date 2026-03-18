from orchestrator.state import GraphState
from orchestrator.service_registry import service_registry
from utils.logger import logger

from utils.graph_utils import is_executed, mark_executed
from utils.constants import DOCUMENT_ANALYSIS_NODE


analysis_agent = service_registry.document_analysis_agent


async def document_analysis_node(state: GraphState) -> dict:
    """
    Executes document analysis agent safely.

    Returns partial updates (LangGraph-compatible).
    """

    NODE_NAME = DOCUMENT_ANALYSIS_NODE

    if not state.get("use_document_analysis"):
        return {}

    if is_executed(state, NODE_NAME):
        return {}

    mark_executed(state, NODE_NAME)

    document_id = state.get("document_id")

    if not document_id or document_id in ["", "string"]:
        logger.warning("[DocumentAnalysisNode] Skipping — invalid document_id")
        return {}

    try:
        logger.info("[DocumentAnalysisNode] Running document analysis")

        result = await analysis_agent.run({
            "document_id": document_id
        })

        updates = {}

        
        # Success
        if result.get("status") == "success":

            updates["document_analysis"] = result.get("analysis")

    
        # Failure 
        else:

            error_msg = result.get("error", "Analysis failed")

            logger.warning(f"[DocumentAnalysisNode] Failed: {error_msg}")

            updates["errors"] = [
                f"Document analysis error: {error_msg}"
            ]

            # Graceful fallback 
            updates["document_analysis"] = (
                "I couldn't fully analyze the document due to system limitations. "
                "You can ask specific questions about the document instead."
            )

    
        # Observability 
        updates.setdefault("agents_used", []).append("document_analysis_agent")

        updates.setdefault("agent_outputs", {})[
            "document_analysis_agent"
        ] = result

        updates.setdefault("execution_trace", []).append({
            "agent": "document_analysis_agent",
            "status": result.get("status"),
            "analysis_time": result.get("analysis_time")
        })

        return updates

    except Exception as e:

        logger.error("[DocumentAnalysisNode] Failure", exc_info=True)

        return {
            "errors": [str(e)],
            "document_analysis": (
                "Something went wrong while analyzing the document."
            )
        }