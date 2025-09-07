from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from services.chatbot_service import get_chatbot_response
from services.rag_service import rag_service
from utils.logger import logger

router = APIRouter()

# Pydantic Models for GENERAL Chat
class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="The user's question for the general chatbot.")

class ChatResponse(BaseModel):
    response: str = Field(..., description="The chatbot's generated response.")

# Pydantic Models for RAG Chat
class RagChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="The user's question about a specific document.")
    document_id: str = Field(..., description="The unique ID of the document to query against.")

class RagChatResponse(BaseModel):
    answer: str = Field(..., description="The answer generated from the document context.")
    sources: str = Field(..., description="The source text from the document used to generate the answer.")

# API Endpoints 
@router.post(
    "/chat", response_model=ChatResponse,
    tags=["Chatbot"],
    summary="Get a general response from the chatbot",
    description="Sends a prompt to the general knowledge chatbot (does not use any uploaded documents)."
)
async def handle_general_chat(request: ChatRequest):
    
    logger.info(f"Received general chat request: '{request.prompt[:50]}...'")
    try:
        chatbot_reply = await get_chatbot_response(request.prompt)
        if "Error:" in chatbot_reply:
             raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=chatbot_reply)
        return ChatResponse(response=chatbot_reply)
    except Exception as e:
        logger.error(f"An unexpected error occurred in the general chat endpoint: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="An internal error occurred.")


@router.post(
    "/chat/rag",
    response_model=RagChatResponse,
    tags=["Chatbot", "RAG"],
    summary="Chat with a specific document (RAG)",
    description="Asks a question about a previously uploaded document using its document_id."
)
async def handle_rag_chat(request: RagChatRequest):
    
    logger.info(f"Received RAG chat request for doc '{request.document_id}': '{request.prompt[:50]}...'")
    try:
        result = await rag_service.answer_query(
            prompt=request.prompt,
            document_id=request.document_id
        )
        if "Error:" in result.get("answer", ""):
            raise HTTPException(status_code=500, detail=result["answer"])

        return RagChatResponse(answer=result.get("answer", ""), sources=result.get("sources", ""))

    except Exception as e:
        logger.error(f"An unexpected error occurred in the RAG chat endpoint: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="An internal error occurred.")

