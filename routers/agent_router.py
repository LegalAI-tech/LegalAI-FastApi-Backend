"""
Agent Router - Updated to work with the custom async agent implementation.
Minor changes to handle the new async agent interface properly.
"""

from fastapi import APIRouter, HTTPException, status, UploadFile, File, Form
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
import uuid
import os
from pathlib import Path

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
    tools_used: Optional[List[str]] = Field(None, description="List of tools used by the agent")

class BatchChatRequest(BaseModel):
    questions: List[str] = Field(..., min_items=1, max_items=10, description="List of questions to ask")
    document_id: str = Field(..., description="Document ID to query")
    session_id: Optional[str] = Field(None, description="Optional session ID")

class BatchChatResponse(BaseModel):
    responses: List[Dict[str, str]] = Field(..., description="List of question-answer pairs")
    session_id: Optional[str] = Field(None, description="Session ID")
    document_id: str = Field(..., description="Document ID that was queried")

class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000, description="Text to translate")
    source_language: str = Field(..., description="Source language code (e.g., 'en', 'hi')")
    target_language: str = Field(..., description="Target language code (e.g., 'en', 'hi')")
    session_id: Optional[str] = Field(None, description="Optional session ID")

class TranslateResponse(BaseModel):
    original_text: str = Field(..., description="Original text")
    translated_text: str = Field(..., description="Translated text")
    source_language: str = Field(..., description="Source language")
    target_language: str = Field(..., description="Target language")
    session_id: Optional[str] = Field(None, description="Session ID")

class DocumentGenerationRequest(BaseModel):
    template_name: str = Field(..., description="Name of the template to use")
    template_data: Dict[str, Any] = Field(..., description="Data to populate the template")
    session_id: Optional[str] = Field(None, description="Optional session ID")

class DocumentGenerationResponse(BaseModel):
    generated_document: str = Field(..., description="Generated document content")
    template_name: str = Field(..., description="Template used")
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
        
        # Invoke the agent (now uses custom async executor)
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
    file: UploadFile = File(..., description="Document file to upload"),
    initial_message: str = Form("Please analyze this document", description="Initial message to send to the agent"),
    session_id: Optional[str] = Form(None, description="Optional session ID")
):
    """Upload a document and immediately start chatting with the agent about it."""
    
    logger.info(f"Upload and chat request for file: {file.filename}")
    
    try:
        # Generate session ID if not provided
        if not session_id:
            session_id = str(uuid.uuid4())
        
        # Validate file
        if not file.filename:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No file provided"
            )
        
        # Check file size (e.g., 50MB limit)
        file.file.seek(0, 2)  # Seek to end
        file_size = file.file.tell()
        file.file.seek(0)  # Reset to beginning
        
        if file_size > 50 * 1024 * 1024:  # 50MB
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail="File size exceeds 50MB limit"
            )
        
        # Check file type
        allowed_extensions = {'.pdf', '.doc', '.docx', '.txt', '.md'}
        file_extension = Path(file.filename).suffix.lower()
        
        if file_extension not in allowed_extensions:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported file type. Allowed: {', '.join(allowed_extensions)}"
            )
        
        # Generate document ID
        document_id = str(uuid.uuid4())
        
        # Upload to storage
        try:
            storage_result = await upload_to_hf_hub(file, document_id)
            storage_url = storage_result.get("url", "")
            
            if not storage_url:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Failed to upload document to storage"
                )
        
        except Exception as e:
            logger.error(f"Storage upload failed: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to upload document. Please try again."
            )
        
        # Initialize agent if needed
        if not enhanced_agent_service.initialized:
            await enhanced_agent_service.initialize()
        
        # Wait a moment for document processing (you might want to implement proper async processing)
        import asyncio
        await asyncio.sleep(2)
        
        # Chat with agent about the document
        try:
            agent_result = await enhanced_agent_service.invoke(
                message=initial_message,
                document_id=document_id,
                session_id=session_id
            )
            
            return AgentUploadAndChatResponse(
                document_id=document_id,
                storage_url=storage_url,
                agent_response=agent_result["response"],
                classification_result=None,  # You can add document classification here if available
                session_id=session_id,
                tools_used=agent_result.get("tools_used", [])
            )
        
        except Exception as e:
            logger.error(f"Agent conversation failed after upload: {e}")
            # Still return the upload success but with an error message
            return AgentUploadAndChatResponse(
                document_id=document_id,
                storage_url=storage_url,
                agent_response=f"Document uploaded successfully, but I encountered an error analyzing it: {str(e)}",
                classification_result=None,
                session_id=session_id,
                tools_used=[]
            )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in upload and chat endpoint: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process document upload and chat request."
        )


@router.post(
    "/batch-chat",
    response_model=BatchChatResponse,
    summary="Ask Multiple Questions About a Document",
    description="""
    Efficiently ask multiple questions about a single document in one request.
    This uses the batch_questions tool from the agent service for optimal performance.
    """
)
async def batch_chat_with_document(request: BatchChatRequest):
    """Ask multiple questions about a document efficiently."""
    
    logger.info(f"Batch chat request with {len(request.questions)} questions for doc: {request.document_id}")
    
    try:
        # Generate session ID if not provided
        if not request.session_id:
            request.session_id = str(uuid.uuid4())
        
        # Initialize agent if needed
        if not enhanced_agent_service.initialized:
            await enhanced_agent_service.initialize()
        
        # Format questions for batch tool
        questions_str = ";".join(request.questions)
        batch_message = f"Please answer these questions about the document: {questions_str}"
        
        # Invoke agent with batch processing
        result = await enhanced_agent_service.invoke(
            message=batch_message,
            document_id=request.document_id,
            session_id=request.session_id
        )
        
        # Parse the batch response back into individual Q&A pairs
        responses = []
        response_text = result["response"]
        
        # Simple parsing - in production you'd want more robust parsing
        qa_pairs = response_text.split("**Q")
        for i, qa_pair in enumerate(qa_pairs[1:], 1):  # Skip first empty split
            if "**" in qa_pair:
                question_part = qa_pair.split("**")[0].strip()
                answer_part = qa_pair.split("**", 1)[1].strip() if "**" in qa_pair else ""
                
                # Clean up the question (remove the number and colon)
                question = question_part.split(":", 1)[1].strip() if ":" in question_part else question_part
                
                responses.append({
                    "question": request.questions[i-1] if i-1 < len(request.questions) else question,
                    "answer": answer_part
                })
        
        # Fallback if parsing fails
        if not responses:
            for i, question in enumerate(request.questions):
                responses.append({
                    "question": question,
                    "answer": f"Part of batch response: {response_text}"
                })
        
        return BatchChatResponse(
            responses=responses,
            session_id=request.session_id,
            document_id=request.document_id
        )
        
    except Exception as e:
        logger.error(f"Error in batch chat endpoint: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process batch questions."
        )


@router.post(
    "/translate",
    response_model=TranslateResponse,
    summary="Translate Text",
    description="Translate text between supported languages using the agent's translation service."
)
async def translate_text_endpoint(request: TranslateRequest):
    """Translate text between languages."""
    
    logger.info(f"Translation request: {request.source_language} -> {request.target_language}")
    
    try:
        # Generate session ID if not provided
        if not request.session_id:
            request.session_id = str(uuid.uuid4())
        
        # Initialize agent if needed
        if not enhanced_agent_service.initialized:
            await enhanced_agent_service.initialize()
        
        # Format translation message for agent
        translate_message = f"Please translate this text from {request.source_language} to {request.target_language}: {request.text}"
        
        # Invoke agent
        result = await enhanced_agent_service.invoke(
            message=translate_message,
            session_id=request.session_id
        )
        
        # Extract translated text from response
        response_text = result["response"]
        
        # Simple extraction - look for translation result
        if "**Translation" in response_text:
            translated_text = response_text.split("**Translation")[1].split("**")[1].strip()
        else:
            translated_text = response_text
        
        return TranslateResponse(
            original_text=request.text,
            translated_text=translated_text,
            source_language=request.source_language,
            target_language=request.target_language,
            session_id=request.session_id
        )
        
    except Exception as e:
        logger.error(f"Error in translation endpoint: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to translate text."
        )


@router.post(
    "/generate-document",
    response_model=DocumentGenerationResponse,
    summary="Generate Legal Document",
    description="Generate a legal document from a template with provided data."
)
async def generate_document_endpoint(request: DocumentGenerationRequest):
    """Generate a legal document from template."""
    
    logger.info(f"Document generation request for template: {request.template_name}")
    
    try:
        # Generate session ID if not provided
        if not request.session_id:
            request.session_id = str(uuid.uuid4())
        
        # Initialize agent if needed
        if not enhanced_agent_service.initialized:
            await enhanced_agent_service.initialize()
        
        # Format generation message for agent
        import json
        data_json = json.dumps(request.template_data)
        generate_message = f"Please generate a document using template '{request.template_name}' with this data: {data_json}"
        
        # Invoke agent
        result = await enhanced_agent_service.invoke(
            message=generate_message,
            session_id=request.session_id
        )
        
        # Extract generated document from response
        response_text = result["response"]
        
        # Simple extraction - look for generated document
        if "**Generated Document" in response_text:
            generated_doc = response_text.split("**Generated Document")[1].split("**")[1].strip()
        else:
            generated_doc = response_text
        
        return DocumentGenerationResponse(
            generated_document=generated_doc,
            template_name=request.template_name,
            session_id=request.session_id
        )
        
    except Exception as e:
        logger.error(f"Error in document generation endpoint: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate document."
        )


@router.get(
    "/templates",
    response_model=Dict[str, List[str]],
    summary="Get Available Templates",
    description="Get list of available document templates for generation."
)
async def get_available_templates():
    """Get list of available document templates."""
    
    try:
        # Initialize agent if needed
        if not enhanced_agent_service.initialized:
            await enhanced_agent_service.initialize()
        
        # Use agent to get templates
        result = await enhanced_agent_service.invoke(
            message="What document templates are available?",
            session_id=str(uuid.uuid4())
        )
        
        # Extract template list from response
        response_text = result["response"]
        templates = []
        
        # Parse templates from response
        if "**Available Document Templates:**" in response_text:
            template_section = response_text.split("**Available Document Templates:**")[1]
            for line in template_section.split("\n"):
                if line.strip().startswith("•"):
                    template = line.strip()[1:].strip()
                    templates.append(template)
        
        return {"templates": templates}
        
    except Exception as e:
        logger.error(f"Error getting templates: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve available templates."
        )


@router.get(
    "/languages",
    response_model=Dict[str, List[str]],
    summary="Get Supported Languages",
    description="Get list of supported languages for translation."
)
async def get_supported_languages():
    """Get list of supported languages for translation."""
    
    try:
        # Initialize agent if needed
        if not enhanced_agent_service.initialized:
            await enhanced_agent_service.initialize()
        
        # Use agent to get languages
        result = await enhanced_agent_service.invoke(
            message="What languages are supported for translation?",
            session_id=str(uuid.uuid4())
        )
        
        # Extract language list from response
        response_text = result["response"]
        languages = []
        
        # Parse languages from response
        if "**Supported Translation Languages:**" in response_text:
            language_section = response_text.split("**Supported Translation Languages:**")[1]
            for line in language_section.split("\n"):
                if line.strip().startswith("•"):
                    language = line.strip()[1:].strip()
                    languages.append(language)
        
        return {"languages": languages}
        
    except Exception as e:
        logger.error(f"Error getting languages: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve supported languages."
        )


@router.get(
    "/health",
    summary="Agent Health Check",
    description="Check if the agent service is healthy and operational."
)
async def agent_health_check():
    """Health check endpoint for the agent service."""
    
    try:
        # Initialize agent if needed
        if not enhanced_agent_service.initialized:
            await enhanced_agent_service.initialize()
        
        # Get system status through agent
        result = await enhanced_agent_service.invoke(
            message="What is the current system status?",
            session_id=str(uuid.uuid4())
        )
        
        return {
            "status": "healthy",
            "agent_initialized": enhanced_agent_service.initialized,
            "tools_available": len(enhanced_agent_service.tools),
            "system_status": result["response"]
        }
        
    except Exception as e:
        logger.error(f"Error in health check: {e}")
        return {
            "status": "unhealthy",
            "error": str(e),
            "agent_initialized": enhanced_agent_service.initialized if hasattr(enhanced_agent_service, 'initialized') else False
        }