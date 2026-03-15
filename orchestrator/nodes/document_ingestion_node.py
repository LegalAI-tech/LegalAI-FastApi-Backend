from orchestrator.state import GraphState
from services.rag_service import rag_service
from utils.logger import logger


async def document_ingestion_node(state: GraphState) -> dict:
    """
    Handles document ingestion when a new document is uploaded.

    Converts:
        storage_url → document_id
    """

    storage_url = state.get("storage_url")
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

        return {
            "document_id": document_id,
            "ingested_document_id": document_id,
            "agents_used": ["document_ingestion"],
            "execution_trace": [{
                "node": "document_ingestion",
                "document_id": document_id
            }]
        }

    except Exception as e:
        logger.error("[DocumentIngestionNode] Failure", exc_info=True)

        return {
            "errors": [str(e)]
        }