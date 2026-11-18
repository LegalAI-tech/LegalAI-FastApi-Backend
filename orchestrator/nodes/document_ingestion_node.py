from orchestrator.state import GraphState
from services.document_ownership import DocumentOwner
from services.rag_service import rag_service
from utils.logger import logger

from utils.graph_utils import is_executed
from utils.constants import DOCUMENT_INGESTION_NODE


def _sanitize(value):
    if not value or str(value).strip().lower() == "string":
        return None
    return str(value).strip()


async def document_ingestion_node(state: GraphState) -> dict:

    NODE_NAME = DOCUMENT_INGESTION_NODE

    if is_executed(state, NODE_NAME):
        return {
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "skipped",
                "reason": "already_executed"
            }]
        }

    storage_url = _sanitize(state.get("storage_url"))
    filename = state.get("filename")

    if not storage_url:
        return {
            "executed_nodes": {NODE_NAME},
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "skipped",
                "reason": "no_storage_url"
            }]
        }

    tenant_id = state.get("tenant_id")

    if not tenant_id:
        logger.error("[DocumentIngestionNode] Refusing to ingest a document without an owner")
        return {
            "executed_nodes": {NODE_NAME},
            "errors": ["Document ingestion requires an owner"],
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "failed",
                "reason": "missing_tenant"
            }]
        }

    if state.get("document_id"):
        return {
            "executed_nodes": {NODE_NAME},
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "skipped",
                "reason": "document_already_ingested"
            }]
        }

    try:

        logger.info(
            f"[DocumentIngestionNode] Starting ingestion for '{filename}'"
        )

        document_id = await rag_service.ingest_document(
            storage_url=storage_url,
            filename=filename or "uploaded_document",
            owner=DocumentOwner(tenant_id=tenant_id, matter_id=state.get("owner_matter_id"))
        )

        if not document_id:
            raise RuntimeError("Document ingestion failed: empty document_id")
        
        logger.info(f"[DocumentIngestionNode] Ingestion completed. document_id={document_id}")

        return {
            "document_id": document_id,
            "ingested_document_id": document_id,
            "executed_nodes": {NODE_NAME},
            "agents_used": ["document_ingestion"],
            "agent_outputs": {
                "document_ingestion": {
                    "document_id": document_id,
                    "filename": filename
                }
            },
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "completed",
                "document_id": document_id,
                "filename": filename
            }]
        }

    except Exception as e:

        logger.error("[DocumentIngestionNode] Failure", exc_info=True)

        return {
            "executed_nodes": {NODE_NAME},
            "agents_used": ["document_ingestion"],
            "errors": [str(e)],
            "execution_trace": [{
                "node": NODE_NAME,
                "status": "failed",
                "error": str(e)
            }]
        }