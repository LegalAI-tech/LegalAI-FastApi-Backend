from orchestrator.state import GraphState
from orchestrator.service_registry import service_registry
from utils.logger import logger


analysis_agent = service_registry.document_analysis_agent


async def document_analysis_node(state: GraphState) -> GraphState:
    """
    Executes document analysis agent.
    """

    if not state.get("use_document_analysis"):
        return state

    document_id = state.get("document_id")

    if not document_id:
        logger.warning("[DocumentAnalysisNode] Skipping — no document_id")
        return state

    try:

        logger.info("[DocumentAnalysisNode] Running document analysis")

        result = await analysis_agent.run({
            "document_id": document_id
        })

        if result.get("status") == "success":

            state["document_analysis"] = result.get("analysis")

        else:

            state.setdefault("errors", []).append(
                f"Document analysis error: {result.get('status')}"
            )

        
        # Observability
        state.setdefault("agents_used", []).append(
            "document_analysis_agent"
        )

        state.setdefault("agent_outputs", {})[
            "document_analysis_agent"
        ] = result

        state.setdefault("execution_trace", []).append({
            "agent": "document_analysis_agent",
            "status": result.get("status"),
            "analysis_time": result.get("analysis_time")
        })

        return state

    except Exception as e:

        logger.error("[DocumentAnalysisNode] Failure", exc_info=True)

        state.setdefault("errors", []).append(str(e))

        return state