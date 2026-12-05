from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from services.document_ownership import DocumentOwner, is_valid_document_id
from services.rag_service import DocumentOwnershipConflict, rag_service
from utils.logger import logger
from utils.auth import ServiceCaller, require_internal_auth

router = APIRouter(prefix="/documents")


class OwnerAssignment(BaseModel):
    storage_url: str = Field(..., description="URL the upload endpoint returned for the file")
    tenant_id: str = Field(..., min_length=1, description="Owner, e.g. lawyer:<id> or citizen:<id>")
    matter_id: Optional[str] = Field(None, description="Matter the document belongs to, if any")
    legacy_document_id: Optional[str] = Field(None, description="Random ID the original upload returned")
    file_name: Optional[str] = Field(None, description="Original file name, for display")


class AssignOwnersRequest(BaseModel):
    documents: List[OwnerAssignment] = Field(..., min_length=1, max_length=200)


class OwnerAssignmentResult(BaseModel):
    storage_url: str
    status: str = Field(..., description="assigned | conflict | invalid | error")
    document_id: Optional[str] = Field(None, description="ID to store from now on")
    chunks_updated: int = 0
    detail: Optional[str] = None


@router.post("/owners", response_model=List[OwnerAssignmentResult])
async def assign_document_owners(req: AssignOwnersRequest):
    """
    One-off backfill: record owners for documents uploaded before ownership
    manifests existed. Run after startup re-indexing has finished.
    """

    if not rag_service.initialized:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG service not initialized."
        )

    # A failed or unfinished re-index would leave chunks unfound, and the
    # caller would store document IDs that point at nothing
    if rag_service.reindexing_in_progress or not rag_service.reindexing_complete:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Re-indexing has not finished. Retry once /health reports it complete."
        )

    results: List[OwnerAssignmentResult] = []

    for item in req.documents:

        if item.legacy_document_id and not is_valid_document_id(item.legacy_document_id):
            results.append(OwnerAssignmentResult(
                storage_url=item.storage_url, status="invalid", detail="Invalid legacy_document_id"
            ))
            continue

        try:
            outcome = await rag_service.assign_owner(
                storage_url=item.storage_url,
                owner=DocumentOwner(tenant_id=item.tenant_id, matter_id=item.matter_id),
                legacy_document_id=item.legacy_document_id,
                file_name=item.file_name,
            )
            results.append(OwnerAssignmentResult(
                storage_url=item.storage_url, status="assigned", **outcome
            ))

        except ValueError as e:
            results.append(OwnerAssignmentResult(
                storage_url=item.storage_url, status="invalid", detail=str(e)
            ))

        except DocumentOwnershipConflict as e:
            results.append(OwnerAssignmentResult(
                storage_url=item.storage_url, status="conflict", detail=str(e)
            ))

        except Exception:
            logger.error(f"Owner assignment failed for {item.storage_url}", exc_info=True)
            results.append(OwnerAssignmentResult(
                storage_url=item.storage_url, status="error", detail="Assignment failed; see server logs"
            ))

    return results

@router.delete("/{document_id}")
async def delete_document(document_id: str, caller: ServiceCaller = Depends(require_internal_auth)):
    if not is_valid_document_id(document_id):
        raise HTTPException(status_code=400, detail="Invalid document ID")
    if caller.user_role != "LAWYER" or not caller.tenant_id or not caller.matter_id:
        raise HTTPException(status_code=403, detail="A matter-scoped lawyer token is required")
    if not rag_service.initialized:
        raise HTTPException(status_code=503, detail="Document storage unavailable")
    try:
        await rag_service.delete_document(document_id, DocumentOwner(caller.tenant_id, caller.matter_id))
    except PermissionError:
        raise HTTPException(status_code=409, detail="Document ownership requires reconciliation")
    return {"deleted": True}
