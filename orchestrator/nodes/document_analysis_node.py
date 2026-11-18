from orchestrator.state import GraphState
from orchestrator.service_registry import service_registry
from utils.logger import logger

from utils.graph_utils import is_executed
from utils.constants import DOCUMENT_ANALYSIS_NODE


analysis_agent = service_registry.document_analysis_agent


def _sanitize(value):
    if not value or str(value).strip().lower() == "string":
        return None
    return str(value).strip()


async def document_analysis_node(state: GraphState) -> dict:

    NODE_NAME = DOCUMENT_ANALYSIS_NODE

    if not state.get("use_document_analysis"):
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
        logger.warning("[DocumentAnalysisNode] Skipping — invalid document_id")
        return {
            "executed_nodes": {NODE_NAME},
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "skipped",
                "reason": "invalid_document_id"
            }]
        }

    try:

        logger.info("[DocumentAnalysisNode] Running document analysis")

        result = await analysis_agent.run({
            "document_id": document_id,
            "tenant_id": state.get("tenant_id")
        })

        success = result.get("status") == "success"

        if success:

            analysis = result.get("analysis")

            if not analysis:
                raise RuntimeError("Empty analysis result")

            return {
                "document_analysis": analysis,
                "executed_nodes": {NODE_NAME},
                "agents_used": ["document_analysis_agent"],
                "agent_outputs": {
                    "document_analysis_agent": {
                        "response": analysis
                    }
                },
                "execution_trace": [{
                    "node": NODE_NAME,
                    "status": "completed",
                    "analysis_time": result.get("analysis_time")
                }]
            }

        error_msg = result.get("analysis") or f"Analysis failed with status: {result.get('status')}"
        logger.warning(f"[DocumentAnalysisNode] Agent failed: {error_msg}")

        fallback = (
            "I couldn't fully analyze the document due to system limitations. "
            "You can ask specific questions about the document instead."
        )

        return {
            "document_analysis": fallback,
            "executed_nodes": {NODE_NAME},
            "agents_used": ["document_analysis_agent"],
            "agent_outputs": {
                "document_analysis_agent": {
                    "response": fallback
                }
            },
            "errors": [f"Document analysis error: {error_msg}"],
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "fallback",
                "error": error_msg,
                "analysis_time": result.get("analysis_time")
            }]
        }

    except Exception as e:

        logger.error("[DocumentAnalysisNode] Failure", exc_info=True)

        fallback = "Something went wrong while analyzing the document."

        return {
            "document_analysis": fallback,
            "executed_nodes": {NODE_NAME},
            "agents_used": ["document_analysis_agent"],
            "agent_outputs": {
                "document_analysis_agent": {
                    "response": fallback
                }
            },
            "errors": [str(e)],
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "failed",
                "error": str(e)
            }]
        }