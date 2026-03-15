from orchestrator.state import GraphState
from services.rag_service import rag_service
from utils.logger import logger


async def document_ingestion_node(state: GraphState) -> GraphState:
    """
    Handles document ingestion when a new document is uploaded.

    Converts:
        storage_url → document_id

    This node calls the RAG ingestion pipeline and updates the state.
    """

    storage_url = state.get("storage_url")
    filename = state.get("filename")

    # Skip if no upload detected
    if not storage_url:
        return state

    # Skip if already ingested
    if state.get("document_id"):
        logger.info("[DocumentIngestionNode] Document already ingested")
        return state

    try:

        logger.info(
            f"[DocumentIngestionNode] Starting ingestion for '{filename}'"
        )

        document_id = await rag_service.ingest_document(
            storage_url=storage_url,
            filename=filename or "uploaded_document"
        )

        state["document_id"] = document_id
        state["ingested_document_id"] = document_id

        logger.info(
            f"[DocumentIngestionNode] Ingestion completed. document_id={document_id}"
        )

        # Observability
        state.setdefault("execution_trace", []).append({
            "node": "document_ingestion",
            "document_id": document_id
        })

        state.setdefault("agents_used", []).append("document_ingestion")

        return state

    except Exception as e:

        logger.error("[DocumentIngestionNode] Failure", exc_info=True)

        state.setdefault("errors", []).append(str(e))

        return state