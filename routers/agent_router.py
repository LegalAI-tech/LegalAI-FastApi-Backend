from typing import Optional, List, Any
from fastapi import APIRouter, HTTPException, UploadFile, File, Form, status
from pydantic import BaseModel
import uuid

from services.rag_service import rag_service
from services.enhanced_agent_service import enhanced_agent_service
from utils.logger import logger
from utils.storage import upload_to_hf_hub

router = APIRouter(prefix="/api/v1/agent")


class AgentChatRequest(BaseModel):
    message: str
    document_id: Optional[str] = ""
    session_id: Optional[str] = ""


class AgentChatResponse(BaseModel):
    response: str
    session_id: str
    tools_used: List[str]
    intermediate_steps: List[Any]
    raw_results: List[Any]


@router.post("/chat", response_model=AgentChatResponse)
async def agent_chat(req: AgentChatRequest):
    try:
        if not enhanced_agent_service.initialized:
            await enhanced_agent_service.initialize()
        result = await enhanced_agent_service.invoke(
            req.message,
            document_id=req.document_id or None,
            session_id=req.session_id or None
        )
        session = result.get("session_id") or str(uuid.uuid4())
        return AgentChatResponse(
            response=result["response"],
            session_id=session,
            tools_used=result["tools_used"],
            intermediate_steps=result["intermediate_steps"],
            raw_results=result["raw_results"]
        )
    except Exception as e:
        logger.error(f"Agent chat error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The agent encountered an internal error. Please try again."
        )


class UploadAndChatResponse(BaseModel):
    document_id: str
    storage_url: str
    agent_response: Any
    session_id: str
    tools_used: List[str]
    intermediate_steps: List[Any]
    raw_results: List[Any]


@router.post("/upload-and-chat", response_model=UploadAndChatResponse)
async def upload_and_chat(
    file: UploadFile = File(...),
    initial_message: str = Form("Please analyze this document"),
    session_id: str = Form("")
):
    try:
        # Step 1: Upload to HuggingFace Hub
        url = await upload_to_hf_hub(file)
        if not url:
            raise HTTPException(status_code=500, detail="Failed to upload document.")

        # Step 2: Ingest into RAG pipeline
        if not rag_service.initialized:
            await rag_service.initialize()

        document_id = await rag_service.ingest_document(url, file.filename)

        # Step 3: Ensure agent initialized
        if not enhanced_agent_service.initialized:
            await enhanced_agent_service.initialize()

        # Step 4: Build prompt and invoke agent
        prompt = f"{initial_message}\n\nDocument ID: {document_id}"
        result = await enhanced_agent_service.invoke(
            prompt,
            document_id=document_id,
            session_id=session_id
        )

        session = result.get("session_id") or str(uuid.uuid4())
        return UploadAndChatResponse(
            document_id=document_id,
            storage_url=url,
            agent_response=result["response"],
            session_id=session,
            tools_used=result["tools_used"],
            intermediate_steps=result["intermediate_steps"],
            raw_results=result["raw_results"]
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Upload and chat error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The agent encountered an internal error. Please try again."
        )



class ToolInfo(BaseModel):
    name: str
    description: str
    params: str


class CapabilitiesResponse(BaseModel):
    name: str
    version: str
    model: str
    tools: List[ToolInfo]
    max_iterations: int
    supported_languages: List[str]
    disclaimer: str


@router.get("/capabilities", response_model=CapabilitiesResponse)
async def get_capabilities():
    try:
        if not enhanced_agent_service.initialized:
            await enhanced_agent_service.initialize()
        return enhanced_agent_service.get_capabilities()
    except Exception as e:
        logger.error(f"Capabilities error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not retrieve agent capabilities."
        )
