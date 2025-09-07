import typing as t
from fastapi import APIRouter, UploadFile, File, HTTPException, status
from pydantic import BaseModel, Field

from services.legal_service import classify_document_with_hf
from services.rag_service import rag_service
from utils.storage import upload_to_hf_hub
from utils.logger import logger

router = APIRouter(prefix="/document", tags=["Document Processing"])

class StatusResponse(BaseModel):
    success: bool
    result: t.Union[t.Dict[str, t.Any], str]

class DocumentProcessResponse(BaseModel):
    """Defines the final, detailed response after a document is processed."""
    storage_url: str
    classification_status: StatusResponse
    rag_status: StatusResponse

class SuggestionRequest(BaseModel):
    """Defines the request for the on-demand analysis feature."""
    document_id: str

class SuggestionResponse(BaseModel):
    """Defines the response for the on-demand analysis feature."""
    analysis: str

# API Endpoints 

@router.post(
    "/upload-and-process",
    response_model=DocumentProcessResponse,
    summary="Upload, Store, Classify, and Index a Document",
    description="The primary endpoint for document processing. It performs multiple independent AI tasks and returns a consolidated status."
)
async def handle_document_upload(file: UploadFile = File(...)):
    """
    Orchestrates the entire document processing workflow:
    1. Saves the file to secure storage (critical step).
    2. Calls the specialist classifier model (resilient).
    3. Calls the RAG indexing service (resilient).
    """
    logger.info(f"Received file for full processing: '{file.filename}'")
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    # 1. Store the Document (Critical Path)
    try:
        await file.seek(0) # Reset file pointer before upload
        storage_url = await upload_to_hf_hub(file)
        if not storage_url:
            raise HTTPException(status_code=500, detail="Failed to store the document. Aborting process.")
    except Exception as e:
        logger.error(f"Critical error during file storage: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"An internal error occurred during file storage: {e}")

    # 2. Run Independent AI Services 
    # We will now run the classifier and RAG indexer independently.
    
    results = {"storage_url": storage_url}

    # Call Classifier
    try:
        logger.info("Calling specialist classifier service...")
        classification_result = await classify_document_with_hf(contents, file.filename)
        if "error" in classification_result:
            raise RuntimeError(classification_result["error"])
        results["classification_status"] = {"success": True, "result": classification_result}
        logger.info("Classification service succeeded.")
    except Exception as e:
        logger.error(f"Classifier service failed: {e}")
        results["classification_status"] = {"success": False, "result": f"Classifier service failed: {e}"}

    # Call RAG Indexer 
    try:
        logger.info("Calling RAG indexing service...")
        document_id = await rag_service.ingest_document(storage_url, file.filename)
        results["rag_status"] = {"success": True, "result": {"document_id": document_id}}
        logger.info("RAG indexing service succeeded.")
    except Exception as e:
        logger.error(f"RAG indexing service failed: {e}", exc_info=True)
        results["rag_status"] = {"success": False, "result": f"Document indexing failed: {e}"}

    return DocumentProcessResponse(**results)


@router.post(
    "/suggest",
    response_model=SuggestionResponse,
    summary="Get On-Demand AI Analysis and Suggestions",
    description="Triggers a deep analysis of a previously indexed document to provide a summary and procedural suggestions."
)
async def get_document_suggestions(request: SuggestionRequest):
    """
    Handles on-demand requests for document analysis.
    This is triggered by the user clicking the 'Analyze & Suggest' button.
    """
    logger.info(f"Received request for analysis on document_id: {request.document_id}")
    try:
        analysis_text = await rag_service.get_suggestions_for_document(request.document_id)
        if "Error:" in analysis_text:
             raise HTTPException(status_code=503, detail=analysis_text)
        return SuggestionResponse(analysis=analysis_text)
    except Exception as e:
        logger.error(f"An unexpected error occurred in the suggestion endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="An internal error occurred while generating the analysis.")
