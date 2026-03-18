from orchestrator.state import GraphState
from services.rag_service import rag_service
from utils.logger import logger

from utils.graph_utils import is_executed, mark_executed
from utils.constants import DOCUMENT_INGESTION_NODE


def _sanitize(value):
    """Remove Swagger placeholder values."""
    if value in ["string", "", None]:
        return None
    return value


async def document_ingestion_node(state: GraphState) -> dict:
    """
    Handles document ingestion when a new document is uploaded.

    Converts:
        storage_url → document_id
    """

    NODE_NAME = DOCUMENT_INGESTION_NODE

    if is_executed(state, NODE_NAME):
        return {}

    mark_executed(state, NODE_NAME)

    storage_url = _sanitize(state.get("storage_url"))
    filename = state.get("filename")

    if not storage_url:
        return {}

    if state.get("document_id"):
        logger.info("[DocumentIngestionNode] Document already ingested")
        return {}

    try:
        logger.info(
            f"[DocumentIngestionNode] Starting ingestion for '{filename}'"
        )

        document_id = await rag_service.ingest_document(
            storage_url=storage_url,
            filename=filename or "uploaded_document"
        )

        logger.info(
            f"[DocumentIngestionNode] Ingestion completed. document_id={document_id}"
        )

        updates = {
            "document_id": document_id,
            "ingested_document_id": document_id
        }

        # Observability 
        updates.setdefault("agents_used", []).append("document_ingestion")

        updates.setdefault("agent_outputs", {})[
            "document_ingestion"
        ] = {
            "document_id": document_id,
            "filename": filename
        }

        updates.setdefault("execution_trace", []).append({
            "node": "document_ingestion",
            "document_id": document_id
        })

        return updates

    except Exception as e:
        logger.error("[DocumentIngestionNode] Failure", exc_info=True)

        return {
            "errors": [str(e)]
        }