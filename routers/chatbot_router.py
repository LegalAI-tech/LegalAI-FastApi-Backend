from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field
from typing import List, Optional

from services.chatbot_service import get_chatbot_response
from services.rag_service import rag_service
from utils.logger import logger

router = APIRouter()

# Pydantic Models for GENERAL Chat
class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=2000, description="The user's question for the general chatbot.")
    history: Optional[List[dict]] = Field(default=None, description="Conversation history for context continuity.")
    summary: Optional[str] = Field(default=None, description="Summary of previous interactions.")

class ChatResponse(BaseModel):
    response: str = Field(..., description="The chatbot's generated response.")
    updated_summary: Optional[str] = Field(None, description="Updated summary after the interaction.")

# Enhanced Pydantic Models for RAG Chat
class RagChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=2000, description="The user's question about a specific document.")
    document_id: str = Field(..., description="The unique ID of the document to query against.")

class RagChatResponse(BaseModel):
    answer: str = Field(..., description="The answer generated from the document context.")
    sources: str = Field(..., description="The source text from the document used to generate the answer.")
    status: str = Field(..., description="Query processing status (success, error, no_content, etc.)")
    chunks_used: Optional[int] = Field(None, description="Number of document chunks used for the answer.")
    total_chunks: Optional[int] = Field(None, description="Total number of chunks available for this document.")
    query_time: Optional[float] = Field(None, description="Time taken to process the query in seconds.")

class RagBatchChatRequest(BaseModel):
    document_id: str = Field(..., description="The unique ID of the document to query against.")
    prompts: list[str] = Field(..., min_items=1, max_items=5, description="List of questions (max 5).")

# System Status Models
class IndexingStatusResponse(BaseModel):
    initialized: bool = Field(..., description="Whether the RAG service is initialized.")
    reindexing_in_progress: bool = Field(..., description="Whether background re-indexing is currently running.")
    reindexing_complete: bool = Field(..., description="Whether background re-indexing has completed.")
    background_task_status: str = Field(..., description="Status of the background indexing task.")

# API Endpoints 
@router.post(
    "/chat", 
    response_model=ChatResponse,
    summary="Get a general response from the chatbot",
    description="Sends a prompt to the general knowledge chatbot (does not use any uploaded documents)."
)
async def handle_general_chat(request: ChatRequest):
    """Handle general chatbot queries without document context."""
    
    logger.info(f"Received general chat request: '{request.prompt[:50]}...'")
    try:
        chatbot_reply, update_summary = await get_chatbot_response(request.prompt, request.history, request.summary)
        
        if "Error:" in chatbot_reply:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, 
                detail=chatbot_reply
            )
            
        return ChatResponse(response=chatbot_reply, updated_summary=update_summary)
        
    except HTTPException:
        raise  
    except Exception as e:
        logger.error(f"Unexpected error in general chat endpoint: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, 
            detail="An internal error occurred while processing your request."
        )


@router.post(
    "/chat/rag",
    response_model=RagChatResponse,
    tags=["RAG"],
    summary="Chat with a specific document (RAG)",
    description="Ask questions about a previously uploaded document using its document_id. Provides enhanced status information and performance metrics."
)
async def handle_rag_chat(request: RagChatRequest):
    """Handle RAG-based queries against specific documents with enhanced status reporting."""
    
    logger.info(f"Received RAG chat request for doc '{request.document_id}': '{request.prompt[:50]}...'")
    
    if not rag_service.initialized:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG service is still initializing. Please try again in a few moments."
        )
    
    try:
        result = await rag_service.answer_query(
            prompt=request.prompt,
            document_id=request.document_id
        )
        
        result_status = result.get("status", "unknown")
        answer = result.get("answer", "")
        
        if result_status == "error":
            # Internal error occurred
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=answer or "An internal error occurred during query processing."
            )
        elif result_status == "no_content":
            # Document not found or not indexed yet
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=answer or "Document not found or not yet indexed."
            )
        elif result_status == "retrieval_failed":
            # Could not retrieve relevant content
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=answer or "Could not retrieve relevant content from the document."
            )
        
        # Successful response
        return RagChatResponse(
            answer=answer,
            sources=result.get("sources", ""),
            status=result_status,
            chunks_used=result.get("chunks_used"),
            total_chunks=result.get("total_chunks"),
            query_time=result.get("query_time")
        )

    except HTTPException:
        raise  
    except Exception as e:
        logger.error(f"Unexpected error in RAG chat endpoint: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred while processing your document query."
        )


@router.get(
    "/status",
    response_model=IndexingStatusResponse,
    tags=["System"],
    summary="Get RAG service status",
    description="Check the current status of the RAG service, including background indexing progress."
)
async def get_rag_status():
    """Get current RAG service and indexing status."""
    
    try:
        status_info = rag_service.get_indexing_status()
        return IndexingStatusResponse(**status_info)
        
    except Exception as e:
        logger.error(f"Error getting RAG status: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not retrieve system status."
        )


@router.post(
    "/chat/rag/batch",
    tags=["Chatbot", "RAG"],
    summary="Ask multiple questions about a document",
    description="Process multiple questions about the same document efficiently."
)
async def handle_rag_batch_chat(request: RagBatchChatRequest):
    """Handle multiple RAG queries for the same document efficiently."""
    
    logger.info(f"Received batch RAG request for doc '{request.document_id}' with {len(request.prompts)} questions")
    
    if not rag_service.initialized:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG service is still initializing. Please try again in a few moments."
        )
    
    try:
        results = []
        
        for i, prompt in enumerate(request.prompts, 1):
            if not prompt.strip():
                continue
                
            logger.info(f"Processing batch question {i}/{len(request.prompts)}")
            
            result = await rag_service.answer_query(
                prompt=prompt.strip(),
                document_id=request.document_id
            )
            
            results.append({
                "question": prompt.strip(),
                "answer": result.get("answer", ""),
                "sources": result.get("sources", ""),
                "status": result.get("status", "unknown"),
                "chunks_used": result.get("chunks_used"),
                "total_chunks": result.get("total_chunks"),
                "query_time": result.get("query_time")
            })
        
        return {
            "document_id": request.document_id,
            "total_questions": len(results),
            "results": results
        }
        
    except Exception as e:
        logger.error(f"Error in batch RAG chat: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred during batch processing."
        )
        
@router.get(
    "/chat/rag/document/{document_id}/info",
    tags=["RAG", "Documents"],
    summary="Get document information",
    description="Get metadata and statistics about a specific document."
)
async def get_document_info(document_id: str):
    """Get information about a specific document."""
    
    try:
        if not rag_service.initialized:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="RAG service is still initializing."
            )
        
        # Get chunk count as a proxy for document existence
        chunk_count = rag_service._get_document_chunk_count(document_id)
        
        if chunk_count == 0:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found or not yet indexed."
            )
        
        return {
            "document_id": document_id,
            "chunk_count": chunk_count,
            "status": "indexed",
            "available_for_queries": True
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting document info: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not retrieve document information."
        )