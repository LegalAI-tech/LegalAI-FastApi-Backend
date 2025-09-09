"""
Agent Router - FastAPI router for the enhanced agent service.
Follows same patterns as existing routers in your project.
"""

from fastapi import APIRouter, HTTPException, status, UploadFile, File
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
import uuid

from services.enhanced_agent_service import enhanced_agent_service
from utils.logger import logger
from utils.storage import upload_to_hf_hub

router = APIRouter(prefix="/api/v1/agent", tags=["AI Agent"])

# Pydantic Models
class AgentChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=5000, description="User's message to the agent")
    document_id: Optional[str] = Field(None, description="Optional document ID for context")
    session_id: Optional[str] = Field(None, description="Optional session ID for conversation continuity")

class AgentChatResponse(BaseModel):
    response: str = Field(..., description="Agent's response")
    session_id: Optional[str] = Field(None, description="Session ID")
    tools_used: Optional[List[str]] = Field(None, description="List of tools used by the agent")
    intermediate_steps: Optional[List[Any]] = Field(None, description="Detailed reasoning steps (debug info)")

class AgentCapabilitiesResponse(BaseModel):
    name: str = Field(..., description="Agent name")
    description: str = Field(..., description="Agent description")
    tools: List[Dict[str, str]] = Field(..., description="Available tools with descriptions")
    features: List[str] = Field(..., description="Supported features")
    supported_languages: List[str] = Field(..., description="Supported translation languages")
    model: str = Field(..., description="Underlying LLM model")
    disclaimer: str = Field(..., description="Legal disclaimer")

class AgentUploadAndChatRequest(BaseModel):
    initial_message: Optional[str] = Field("Please analyze this document", description="Initial message after upload")
    session_id: Optional[str] = Field(None, description="Session ID")

class AgentUploadAndChatResponse(BaseModel):
    document_id: str = Field(..., description="ID of the uploaded document")
    storage_url: str = Field(..., description="Storage URL of the document")
    agent_response: str = Field(..., description="Agent's response about the document")
    classification_result: Optional[Dict[str, Any]] = Field(None, description="Document classification results")
    session_id: Optional[str] = Field(None, description="Session ID")

# API Endpoints

@router.post(
    "/chat",
    response_model=AgentChatResponse,
    summary="Chat with Nyay Mitra AI Agent",
    description="""
    Primary endpoint for interacting with Nyay Mitra, your intelligent legal AI assistant.
    
    The agent can:
    - Answer general legal questions
    - Analyze uploaded documents 
    - Translate legal text between languages
    - Generate legal documents from templates
    - Handle complex multi-step requests
    
    Optionally provide a document_id for document-specific queries.
    """
)
async def agent_chat(request: AgentChatRequest):
    """Main chat endpoint for the AI agent."""
    
    logger.info(f"Agent chat request: '{request.message[:50]}...' (doc_id: {request.document_id})")
    
    try:
        # Generate session ID if not provided
        if not request.session_id:
            request.session_id = str(uuid.uuid4())
        
        # Check if agent is initialized
        if not enhanced_agent_service.initialized:
            await enhanced_agent_service.initialize()
        
        # Invoke the agent
        result = await enhanced_agent_service.invoke(
            message=request.message,
            document_id=request.document_id,
            session_id=request.session_id
        )
        
        return AgentChatResponse(
            response=result["response"],
            session_id=result["session_id"],
            tools_used=result.get("tools_used", []),
            intermediate_steps=result.get("intermediate_steps") if logger.level <= 10 else None  # Only in debug mode
        )
        
    except Exception as e:
        logger.error(f"Error in agent chat endpoint: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="I encountered an internal error while processing your request. Please try again."
        )


@router.get(
    "/capabilities",
    response_model=AgentCapabilitiesResponse,
    summary="Get Agent Capabilities",
    description="Get detailed information about what Nyay Mitra can do, available tools, and supported features."
)
async def get_agent_capabilities():
    """Get information about agent capabilities and features."""
    
    try:
        if not enhanced_agent_service.initialized:
            await enhanced_agent_service.initialize()
            
        capabilities = enhanced_agent_service.get_capabilities()
        return AgentCapabilitiesResponse(**capabilities)
        
    except Exception as e:
        logger.error(f"Error getting agent capabilities: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not retrieve agent capabilities."
        )


@router.post(
    "/upload-and-chat",
    response_model=AgentUploadAndChatResponse,
    summary="Upload Document and Chat with Agent",
    description="""
    Unified endpoint that uploads a document and immediately starts a conversation with the agent about it.
    
    This endpoint:
    1. Uploads and stores the document securely
    2. Processes it for classification and RAG indexing
    3. Starts an immediate conversation with the agent about the document
    
    Perfect for users who want to upload a document and get instant insights.
    """
)
async def upload_and_chat_with_agent(
    file: UploadFile = File(...),
    initial_message: str = "Please analyze this document and provide a summary",
    session_id: Optional[str] = None
):
    """Upload a document and immediately start chatting with the agent about it."""
    
    logger.info(f"Agent upload and chat request: '{file.filename}' with message: '{initial_message[:50]}...'")
    
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please provide a valid file."
        )
    
    try:
        # Generate session ID if not provided
        if not session_id:
            session_id = str(uuid.uuid4())
            
        # Read file content
        contents = await file.read()
        if not contents:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="The uploaded file is empty."
            )
        
        # Upload to storage
        await file.seek(0)  # Reset file pointer
        storage_url = await upload_to_hf_hub(file)
        if not storage_url:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to store the document."
            )
        
        # Import services for document processing
        from services.legal_service import classify_document_with_hf
        from services.rag_service import rag_service
        
        # Initialize agent if needed
        if not enhanced_agent_service.initialized:
            await enhanced_agent_service.initialize()
        
        document_id = None
        classification_result = None
        
        # Process document (classification and RAG indexing in parallel for speed)
        import asyncio
        
        async def classify_doc():
            try:
                return await classify_document_with_hf(contents, file.filename)
            except Exception as e:
                logger.warning(f"Document classification failed: {e}")
                return {"error": str(e)}
        
        async def index_doc():
            try:
                return await rag_service.ingest_document(storage_url, file.filename)
            except Exception as e:
                logger.error(f"Document indexing failed: {e}")
                raise
        
        # Run both operations concurrently
        classification_task = asyncio.create_task(classify_doc())
        indexing_task = asyncio.create_task(index_doc())
        
        # Get results
        classification_result = await classification_task
        document_id = await indexing_task
        
        if not document_id:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to process the document for analysis."
            )
        
        # Chat with agent about the document
        agent_message = f"{initial_message}\n\n[Context: User just uploaded document '{file.filename}' with ID: {document_id}]"
        
        agent_result = await enhanced_agent_service.invoke(
            message=agent_message,
            document_id=document_id,
            session_id=session_id
        )
        
        return AgentUploadAndChatResponse(
            document_id=document_id,
            storage_url=storage_url,
            agent_response=agent_result["response"],
            classification_result=classification_result if "error" not in classification_result else None,
            session_id=session_id
        )
        
    except HTTPException:
        raise  # Re-raise HTTP exceptions
    except Exception as e:
        logger.error(f"Error in upload and chat endpoint: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while processing your document upload."
        )


@router.post(
    "/session/{session_id}/chat",
    response_model=AgentChatResponse,
    summary="Continue conversation in specific session",
    description="Continue a conversation with the agent using a specific session ID for context continuity."
)
async def continue_session_chat(session_id: str, request: AgentChatRequest):
    """Continue a conversation within a specific session."""
    
    logger.info(f"Session chat request for session {session_id}: '{request.message[:50]}...'")
    
    try:
        # Override session_id from URL parameter
        request.session_id = session_id
        
        if not enhanced_agent_service.initialized:
            await enhanced_agent_service.initialize()
        
        result = await enhanced_agent_service.invoke(
            message=request.message,
            document_id=request.document_id,
            session_id=session_id
        )
        
        return AgentChatResponse(
            response=result["response"],
            session_id=session_id,
            tools_used=result.get("tools_used", []),
            intermediate_steps=result.get("intermediate_steps") if logger.level <= 10 else None
        )
        
    except Exception as e:
        logger.error(f"Error in session chat endpoint: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while processing your session request."
        )


@router.get(
    "/health",
    tags=["Health Check"],
    summary="Agent service health check",
    description="Check if the agent service is running and initialized properly."
)
async def agent_health_check():
    """Health check endpoint for the agent service."""
    
    try:
        is_initialized = enhanced_agent_service.initialized
        
        if not is_initialized:
            # Try to initialize if not already done
            await enhanced_agent_service.initialize()
            is_initialized = enhanced_agent_service.initialized
        
        return {
            "status": "healthy" if is_initialized else "initializing",
            "agent_initialized": is_initialized,
            "service": "Nyay Mitra AI Agent",
            "version": "1.0.0"
        }
        
    except Exception as e:
        logger.error(f"Agent health check failed: {e}")
        return {
            "status": "unhealthy",
            "agent_initialized": False,
            "error": str(e),
            "service": "Nyay Mitra AI Agent"
        }