from orchestrator.state import GraphState
from orchestrator.service_registry import service_registry
from utils.logger import logger

analysis_agent = service_registry.document_analysis_agent


async def document_analysis_node(state: GraphState) -> dict:
    """
    Executes document analysis agent.

    Returns partial state updates for safe LangGraph merging.
    """

    if not state.get("use_document_analysis"):
        return {}

    document_id = state.get("document_id")

    if not document_id or document_id == "string":
        logger.warning("[DocumentAnalysisNode] Skipping — invalid document_id")
        return {}

    try:
        logger.info("[DocumentAnalysisNode] Running document analysis")

        result = await analysis_agent.run({
            "document_id": document_id
        })

        updates = {}

        if result.get("status") == "success":
            updates["document_analysis"] = result.get("analysis")

        else:
            updates["errors"] = [
                f"Document analysis error: {result.get('status')}"
            ]

        updates["agents_used"] = ["document_analysis_agent"]

        updates["agent_outputs"] = {
            "document_analysis_agent": result
        }

        updates["execution_trace"] = [{
            "agent": "document_analysis_agent",
            "status": result.get("status"),
            "analysis_time": result.get("analysis_time")
        }]

        return updates

    except Exception as e:
        logger.error("[DocumentAnalysisNode] Failure", exc_info=True)

        return {
            "errors": [str(e)]
        }