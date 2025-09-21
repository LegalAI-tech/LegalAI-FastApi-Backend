from typing import Optional, List, Any, Dict
from fastapi import APIRouter, HTTPException, UploadFile, File, Form, status
from pydantic import BaseModel, Field
import uuid

from services.rag_service import rag_service
from services.enhanced_agent_service import enhanced_agent_service
from services.language_detection_service import language_detection_service
from utils.logger import logger
from utils.storage import upload_to_hf_hub

router = APIRouter(prefix="/api/v1/agent")

class AgentChatRequest(BaseModel):
    message: str = Field(..., description="User's query or message")
    document_id: Optional[str] = Field("", description="Document ID for document-related queries")
    session_id: Optional[str] = Field("", description="Session ID for conversation continuity")
    input_language: Optional[str] = Field(None, description="Input language code (auto-detected if not provided)")
    output_language: Optional[str] = Field(None, description="Output language code (auto-inferred if not provided)")

class LanguageInfo(BaseModel):
    language: str = Field(..., description="Language code")
    confidence: float = Field(..., description="Detection confidence score")
    method: str = Field(..., description="Detection method used")
    supported: bool = Field(..., description="Whether language is supported for translation")
    display_name: str = Field(..., description="Human-readable language name")

class AgentChatResponse(BaseModel):
    response: str = Field(..., description="Agent's response")
    session_id: str = Field(..., description="Session ID")
    tools_used: List[str] = Field(..., description="List of tools used in processing")
    intermediate_steps: List[Any] = Field(..., description="Intermediate processing steps")
    raw_results: List[Any] = Field(..., description="Raw tool results")
    language_info: Optional[Dict[str, Any]] = Field(None, description="Language detection and processing info")

class UploadAndChatResponse(BaseModel):
    document_id: str = Field(..., description="Generated document ID")
    storage_url: str = Field(..., description="Document storage URL")
    agent_response: Any = Field(..., description="Agent's analysis response")
    session_id: str = Field(..., description="Session ID")
    tools_used: List[str] = Field(..., description="List of tools used")
    intermediate_steps: List[Any] = Field(..., description="Intermediate processing steps")
    raw_results: List[Any] = Field(..., description="Raw tool results")
    language_info: Optional[Dict[str, Any]] = Field(None, description="Language processing information")
    # NEW: Add deduplication info
    deduplication_info: Optional[Dict[str, Any]] = Field(None, description="Document deduplication information")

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
    # NEW: Add deduplication capabilities
    deduplication_enabled: Optional[bool] = Field(None, description="Whether document deduplication is enabled")
    deduplication_stats: Optional[Dict[str, Any]] = Field(None, description="Current deduplication statistics")

class LanguageOption(BaseModel):
    code: str = Field(..., description="Language code")
    name: str = Field(..., description="Display name")
    native_name: str = Field(..., description="Native language name")

class SupportedLanguagesResponse(BaseModel):
    total_languages: int = Field(..., description="Total number of supported languages")
    languages: List[LanguageOption] = Field(..., description="List of supported language options")
    default_input: str = Field(..., description="Default input language")
    default_output: str = Field(..., description="Default output language")

# NEW: Deduplication Models
class DuplicateCheckRequest(BaseModel):
    content: str = Field(..., description="Document content as string")
    filename: str = Field(..., description="Original filename")

class DuplicateCheckResponse(BaseModel):
    is_duplicate: bool = Field(..., description="Whether the document is a duplicate")
    existing_document_id: Optional[str] = Field(None, description="ID of existing duplicate document")
    existing_filename: Optional[str] = Field(None, description="Filename of existing document")
    uploaded_at: Optional[str] = Field(None, description="When the original was uploaded")
    content_hash: str = Field(..., description="Content hash (truncated)")
    error: Optional[str] = Field(None, description="Error message if check failed")

class DocumentRegistrationRequest(BaseModel):
    content: str = Field(..., description="Document content as string")
    filename: str = Field(..., description="Original filename")
    document_id: str = Field(..., description="Document ID to register")

class DocumentRegistrationResponse(BaseModel):
    success: bool = Field(..., description="Whether registration was successful")
    document_id: Optional[str] = Field(None, description="Registered document ID")
    filename: Optional[str] = Field(None, description="Registered filename")
    content_hash: Optional[str] = Field(None, description="Content hash (truncated)")
    registered_at: Optional[str] = Field(None, description="Registration timestamp")
    error: Optional[str] = Field(None, description="Error message if registration failed")

class DeduplicationStatsResponse(BaseModel):
    total_documents: int = Field(..., description="Total number of registered documents")
    unique_hashes: int = Field(..., description="Number of unique content hashes")
    service_active: bool = Field(..., description="Whether deduplication service is active")

class DocumentMetadataResponse(BaseModel):
    found: bool = Field(..., description="Whether document metadata was found")
    document_id: Optional[str] = Field(None, description="Document ID")
    filename: Optional[str] = Field(None, description="Original filename")
    content_hash: Optional[str] = Field(None, description="Content hash (truncated)")
    uploaded_at: Optional[str] = Field(None, description="Upload timestamp")
    error: Optional[str] = Field(None, description="Error message if lookup failed")

# NEW: Document Deduplication Endpoints

@router.post("/deduplication/check", response_model=DuplicateCheckResponse)
async def check_document_duplicate(req: DuplicateCheckRequest):
    """Check if a document is a duplicate of an existing document."""
    try:
        if not enhanced_agent_service.initialized:
            await enhanced_agent_service.initialize()
        
        # Convert string content to bytes
        content_bytes = req.content.encode('utf-8')
        
        # Check for duplicate
        existing_doc_id = enhanced_agent_service.check_document_duplicate(content_bytes, req.filename)
        
        if existing_doc_id:
            # Get metadata for the existing document
            metadata = enhanced_agent_service.get_document_metadata(existing_doc_id)
            return DuplicateCheckResponse(
                is_duplicate=True,
                existing_document_id=existing_doc_id,
                existing_filename=metadata.get('filename') if metadata else None,
                uploaded_at=metadata.get('uploaded_at').isoformat() if metadata and metadata.get('uploaded_at') else None,
                content_hash=enhanced_agent_service.executor.get_deduplication_stats().get('content_hash', 'N/A')
            )
        else:
            # Calculate hash for new document
            from services.enhanced_agent_service import doc_dedup_service
            content_hash = doc_dedup_service.get_content_hash(content_bytes)
            return DuplicateCheckResponse(
                is_duplicate=False,
                content_hash=content_hash[:12] + "..."
            )
            
    except Exception as e:
        logger.error(f"Duplicate check error: {e}", exc_info=True)
        return DuplicateCheckResponse(
            is_duplicate=False,
            error=f"Duplicate check failed: {str(e)}",
            content_hash="error"
        )

@router.post("/deduplication/register", response_model=DocumentRegistrationResponse)
async def register_document(req: DocumentRegistrationRequest):
    """Register a new document in the deduplication system."""
    try:
        if not enhanced_agent_service.initialized:
            await enhanced_agent_service.initialize()
        
        # Convert string content to bytes
        content_bytes = req.content.encode('utf-8')
        
        # Register the document
        success = enhanced_agent_service.register_document(content_bytes, req.filename, req.document_id)
        
        if success:
            from services.enhanced_agent_service import doc_dedup_service
            content_hash = doc_dedup_service.get_content_hash(content_bytes)
            return DocumentRegistrationResponse(
                success=True,
                document_id=req.document_id,
                filename=req.filename,
                content_hash=content_hash[:12] + "...",
                registered_at=__import__('datetime').datetime.utcnow().isoformat()
            )
        else:
            return DocumentRegistrationResponse(
                success=False,
                error="Document registration failed"
            )
            
    except Exception as e:
        logger.error(f"Document registration error: {e}", exc_info=True)
        return DocumentRegistrationResponse(
            success=False,
            error=f"Document registration failed: {str(e)}"
        )

@router.get("/deduplication/stats", response_model=DeduplicationStatsResponse)
async def get_deduplication_stats():
    """Get current deduplication service statistics."""
    try:
        if not enhanced_agent_service.initialized:
            await enhanced_agent_service.initialize()
        
        stats = enhanced_agent_service.get_deduplication_stats()
        return DeduplicationStatsResponse(**stats)
        
    except Exception as e:
        logger.error(f"Deduplication stats error: {e}", exc_info=True)
        return DeduplicationStatsResponse(
            total_documents=0,
            unique_hashes=0,
            service_active=False
        )

@router.get("/deduplication/metadata/{document_id}", response_model=DocumentMetadataResponse)
async def get_document_metadata(document_id: str):
    """Get metadata for a specific document."""
    try:
        if not enhanced_agent_service.initialized:
            await enhanced_agent_service.initialize()
        
        metadata = enhanced_agent_service.get_document_metadata(document_id)
        
        if metadata:
            return DocumentMetadataResponse(
                found=True,
                document_id=document_id,
                filename=metadata.get('filename'),
                content_hash=metadata.get('hash', '')[:12] + "..." if metadata.get('hash') else None,
                uploaded_at=metadata.get('uploaded_at').isoformat() if metadata.get('uploaded_at') else None
            )
        else:
            return DocumentMetadataResponse(
                found=False,
                error="Document metadata not found"
            )
            
    except Exception as e:
        logger.error(f"Document metadata lookup error: {e}", exc_info=True)
        return DocumentMetadataResponse(
            found=False,
            error=f"Metadata lookup failed: {str(e)}"
        )

@router.delete("/deduplication/cache/{document_id}")
async def remove_document_from_cache(document_id: str):
    """Remove a document from the deduplication cache."""
    try:
        if not enhanced_agent_service.initialized:
            await enhanced_agent_service.initialize()
        
        success = enhanced_agent_service.remove_document_from_dedup_cache(document_id)
        
        if success:
            return {"success": True, "message": f"Document {document_id} removed from deduplication cache"}
        else:
            return {"success": False, "message": "Failed to remove document from cache"}
            
    except Exception as e:
        logger.error(f"Cache removal error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to remove document from cache: {str(e)}"
        )

@router.delete("/deduplication/cache")
async def clear_deduplication_cache():
    """Clear the entire deduplication cache."""
    try:
        if not enhanced_agent_service.initialized:
            await enhanced_agent_service.initialize()
        
        success = enhanced_agent_service.reset_deduplication_service()
        
        if success:
            return {"success": True, "message": "Deduplication cache cleared successfully"}
        else:
            return {"success": False, "message": "Failed to clear deduplication cache"}
            
    except Exception as e:
        logger.error(f"Cache clear error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to clear deduplication cache: {str(e)}"
        )

# Enhanced existing endpoints with deduplication integration

@router.get("/languages", response_model=SupportedLanguagesResponse)
async def get_supported_languages():
    """Get all supported languages for frontend dropdowns."""
    try:
        if not language_detection_service.initialized:
            language_detection_service.initialize()
            
        language_options = language_detection_service.get_language_options_for_frontend()
        return SupportedLanguagesResponse(**language_options)
    except Exception as e:
        logger.error(f"Error getting supported languages: {e}", exc_info=True)
        # Fallback to basic response
        return SupportedLanguagesResponse(
            total_languages=1,
            languages=[{"code": "en", "name": "English", "native_name": "English"}],
            default_input="en",
            default_output="en"
        )

@router.post("/chat", response_model=AgentChatResponse)
async def agent_chat(req: AgentChatRequest):
    """Enhanced agent chat with automatic language detection and translation."""
    try:
        # Initialize services
        if not enhanced_agent_service.initialized:
            await enhanced_agent_service.initialize()

        # Language processing - only if language detection is available
        language_info = None
        input_lang = None
        output_lang = None
        
        try:
            if not language_detection_service.initialized:
                language_detection_service.initialize()
                
            # Only proceed with language processing if service is available
            if language_detection_service.initialized:
                language_info = {}
                
                # Step 1: Detect input language if not provided or invalid
                if req.input_language and req.input_language.lower() not in ["string", "none", "", "null"]:
                    # User provided a real language code, validate it's supported
                    available_languages = language_detection_service.get_supported_languages()
                    if req.input_language not in available_languages:
                        raise HTTPException(
                            status_code=status.HTTP_400_BAD_REQUEST,
                            detail=f"Input language '{req.input_language}' is not supported. Available: {list(available_languages.keys())}"
                        )
                    detected_input = {
                        "language": req.input_language,
                        "confidence": 1.0,
                        "method": "user_provided",
                        "supported": True,
                        "display_name": available_languages[req.input_language]
                    }
                else:
                    # Auto-detect input language (including when input_language is "string", None, or empty)
                    detected_input = language_detection_service.detect_language(req.message)
                
                language_info["detected_input"] = detected_input
                input_lang = detected_input["language"]
                
                # Step 2: Determine output language
                if req.output_language and req.output_language.lower() not in ["string", "none", "", "null"]:
                    # User provided a real output language, validate it's supported
                    available_languages = language_detection_service.get_supported_languages()
                    if req.output_language not in available_languages:
                        raise HTTPException(
                            status_code=status.HTTP_400_BAD_REQUEST,
                            detail=f"Output language '{req.output_language}' is not supported. Available: {list(available_languages.keys())}"
                        )
                    output_lang = req.output_language
                    output_method = "user_provided"
                else:
                    # Auto-infer output language (including when output_language is "string", None, or empty)
                    output_lang = language_detection_service.infer_output_language(
                        req.message, 
                        detected_input["language"]
                    )
                    output_method = "auto_inferred"
                
                language_info["target_output"] = {
                    "language": output_lang,
                    "method": output_method,
                    "display_name": language_detection_service.get_supported_languages().get(output_lang, output_lang)
                }
                
        except Exception as e:
            logger.warning(f"Language processing failed, continuing without: {e}")
            # Continue without language processing
            pass
        
        # Step 3: Process the request through enhanced agent service
        result = await enhanced_agent_service.invoke(
            message=req.message,
            document_id=req.document_id or None,
            session_id=req.session_id or None,
            input_language=input_lang,
            output_language=output_lang
        )
        
        session = result.get("session_id") or str(uuid.uuid4())
        
        # Add language processing info to result if available
        if language_info:
            language_info["translation_performed"] = result.get("translation_performed", False)
            language_info["processing_language"] = result.get("processing_language", "en")
        
        return AgentChatResponse(
            response=result["response"],
            session_id=session,
            tools_used=result["tools_used"],
            intermediate_steps=result["intermediate_steps"],
            raw_results=result["raw_results"],
            language_info=language_info
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Agent chat error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The agent encountered an internal error. Please try again."
        )

@router.post("/upload-and-chat", response_model=UploadAndChatResponse)
async def upload_and_chat(
    file: UploadFile = File(...),
    initial_message: str = Form("Please analyze this document"),
    session_id: str = Form(""),
    input_language: Optional[str] = Form(None),
    output_language: Optional[str] = Form(None)
):
    """Enhanced upload and chat with language detection, processing, and deduplication."""
    try:
        # NEW: Step 1 - Check for duplicate documents
        deduplication_info = None
        try:
            if not enhanced_agent_service.initialized:
                await enhanced_agent_service.initialize()
            
            # Read file content for duplicate check
            file_content = await file.read()
            file.file.seek(0)  # Reset file pointer for later use
            
            existing_doc_id = enhanced_agent_service.check_document_duplicate(file_content, file.filename)
            
            if existing_doc_id:
                logger.info(f"Duplicate document detected: {file.filename} matches document {existing_doc_id}")
                metadata = enhanced_agent_service.get_document_metadata(existing_doc_id)
                deduplication_info = {
                    "is_duplicate": True,
                    "existing_document_id": existing_doc_id,
                    "existing_filename": metadata.get('filename') if metadata else None,
                    "uploaded_at": metadata.get('uploaded_at').isoformat() if metadata and metadata.get('uploaded_at') else None,
                    "action": "reusing_existing_document"
                }
                
                # Use existing document instead of uploading new one
                document_id = existing_doc_id
                url = f"existing_document_{existing_doc_id}"  # Placeholder URL for existing docs
            else:
                # No duplicate found, proceed with normal upload
                deduplication_info = {
                    "is_duplicate": False,
                    "action": "new_document_uploaded"
                }
                
                # Step 2: Upload to HuggingFace Hub
                url = await upload_to_hf_hub(file)
                if not url:
                    raise HTTPException(status_code=500, detail="Failed to upload document.")

                # Step 3: Ingest into RAG pipeline
                if not rag_service.initialized:
                    await rag_service.initialize()

                document_id = await rag_service.ingest_document(url, file.filename)
                
                # NEW: Register the new document in deduplication system
                enhanced_agent_service.register_document(file_content, file.filename, document_id)
                logger.info(f"Registered new document {document_id} in deduplication system")
                
        except Exception as e:
            logger.error(f"Deduplication check failed, proceeding with normal upload: {e}")
            deduplication_info = {"error": f"Deduplication check failed: {str(e)}"}
            
            # Fallback to normal upload process
            url = await upload_to_hf_hub(file)
            if not url:
                raise HTTPException(status_code=500, detail="Failed to upload document.")

            if not rag_service.initialized:
                await rag_service.initialize()

            document_id = await rag_service.ingest_document(url, file.filename)

        # Step 4: Initialize services
        if not enhanced_agent_service.initialized:
            await enhanced_agent_service.initialize()

        # Step 5: Language processing - only if available
        language_info = None
        input_lang = None
        output_lang = None
        
        try:
            if not language_detection_service.initialized:
                language_detection_service.initialize()
                
            if language_detection_service.initialized:
                language_info = {}
                
                # Detect input language if not provided or invalid
                if input_language and input_language.lower() not in ["string", "none", "", "null"]:
                    available_languages = language_detection_service.get_supported_languages()
                    if input_language not in available_languages:
                        raise HTTPException(
                            status_code=status.HTTP_400_BAD_REQUEST,
                            detail=f"Input language '{input_language}' is not supported."
                        )
                    detected_input = {
                        "language": input_language,
                        "confidence": 1.0,
                        "method": "user_provided",
                        "supported": True,
                        "display_name": available_languages[input_language]
                    }
                else:
                    # Auto-detect input language (including when input_language is "string", None, or empty)
                    detected_input = language_detection_service.detect_language(initial_message)
                
                language_info["detected_input"] = detected_input
                input_lang = detected_input["language"]
                
                # Determine output language
                if output_language and output_language.lower() not in ["string", "none", "", "null"]:
                    available_languages = language_detection_service.get_supported_languages()
                    if output_language not in available_languages:
                        raise HTTPException(
                            status_code=status.HTTP_400_BAD_REQUEST,
                            detail=f"Output language '{output_language}' is not supported."
                        )
                    output_lang = output_language
                    output_method = "user_provided"
                else:
                    # Auto-infer output language (including when output_language is "string", None, or empty)
                    output_lang = language_detection_service.infer_output_language(
                        initial_message, 
                        detected_input["language"]
                    )
                    output_method = "auto_inferred"
                
                language_info["target_output"] = {
                    "language": output_lang,
                    "method": output_method,
                    "display_name": language_detection_service.get_supported_languages().get(output_lang, output_lang)
                }
                
        except Exception as e:
            logger.warning(f"Language processing failed, continuing without: {e}")
            pass

        # Step 6: Process through enhanced agent service
        result = await enhanced_agent_service.invoke(
            message=initial_message,
            document_id=document_id,
            session_id=session_id,
            input_language=input_lang,
            output_language=output_lang
        )

        session = result.get("session_id") or str(uuid.uuid4())
        
        # Add language processing info if available
        if language_info:
            language_info["translation_performed"] = result.get("translation_performed", False)
            language_info["processing_language"] = result.get("processing_language", "en")
        
        return UploadAndChatResponse(
            document_id=document_id,
            storage_url=url,
            agent_response=result["response"],
            session_id=session,
            tools_used=result["tools_used"],
            intermediate_steps=result["intermediate_steps"],
            raw_results=result["raw_results"],
            language_info=language_info,
            deduplication_info=deduplication_info  # NEW: Include deduplication info
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Upload and chat error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The agent encountered an internal error. Please try again."
        )

# Enhanced capabilities endpoint
@router.get("/capabilities", response_model=CapabilitiesResponse)
async def get_capabilities():
    """Get agent capabilities including supported languages and deduplication features."""
    try:
        if not enhanced_agent_service.initialized:
            await enhanced_agent_service.initialize()
        
        # Get base capabilities
        capabilities = enhanced_agent_service.get_capabilities()
        
        # Add language support information if available
        try:
            if not language_detection_service.initialized:
                language_detection_service.initialize()
            
            if language_detection_service.initialized:
                available_languages = language_detection_service.get_supported_languages()
                capabilities["supported_languages"] = list(available_languages.keys())
                capabilities["language_features"] = {
                    "auto_detection": True,
                    "auto_translation": True,
                    "multi_step_processing": True,
                    "total_supported": len(available_languages)
                }
        except Exception as e:
            logger.warning(f"Could not add language features to capabilities: {e}")
            # Keep original capabilities without language features
        
        return capabilities
        
    except Exception as e:
        logger.error(f"Capabilities error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not retrieve agent capabilities."
        )

# New endpoint for language detection only
@router.post("/detect-language")
async def detect_language(text: str):
    """Detect language of input text without processing."""
    try:
        if not language_detection_service.initialized:
            language_detection_service.initialize()
        
        if not language_detection_service.initialized:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Language detection service is not available."
            )
        
        detection_result = language_detection_service.detect_language(text)
        
        # Also provide inferred output language
        inferred_output = language_detection_service.infer_output_language(
            text, detection_result["language"]
        )
        
        return {
            "input_detection": detection_result,
            "suggested_output": {
                "language": inferred_output,
                "display_name": language_detection_service.get_supported_languages().get(inferred_output, inferred_output)
            }
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Language detection error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not detect language."
        )
        
# from typing import Optional, List, Any, Dict
# from fastapi import APIRouter, HTTPException, UploadFile, File, Form, status
# from pydantic import BaseModel, Field
# import uuid

# from services.rag_service import rag_service
# from services.enhanced_agent_service import enhanced_agent_service
# from services.language_detection_service import language_detection_service
# from utils.logger import logger
# from utils.storage import upload_to_hf_hub

# router = APIRouter(prefix="/api/v1/agent")

# class AgentChatRequest(BaseModel):
#     message: str = Field(..., description="User's query or message")
#     document_id: Optional[str] = Field("", description="Document ID for document-related queries")
#     session_id: Optional[str] = Field("", description="Session ID for conversation continuity")
#     input_language: Optional[str] = Field(None, description="Input language code (auto-detected if not provided)")
#     output_language: Optional[str] = Field(None, description="Output language code (auto-inferred if not provided)")

# class LanguageInfo(BaseModel):
#     language: str = Field(..., description="Language code")
#     confidence: float = Field(..., description="Detection confidence score")
#     method: str = Field(..., description="Detection method used")
#     supported: bool = Field(..., description="Whether language is supported for translation")
#     display_name: str = Field(..., description="Human-readable language name")

# class AgentChatResponse(BaseModel):
#     response: str = Field(..., description="Agent's response")
#     session_id: str = Field(..., description="Session ID")
#     tools_used: List[str] = Field(..., description="List of tools used in processing")
#     intermediate_steps: List[Any] = Field(..., description="Intermediate processing steps")
#     raw_results: List[Any] = Field(..., description="Raw tool results")
#     language_info: Optional[Dict[str, Any]] = Field(None, description="Language detection and processing info")

# class UploadAndChatResponse(BaseModel):
#     document_id: str = Field(..., description="Generated document ID")
#     storage_url: str = Field(..., description="Document storage URL")
#     agent_response: Any = Field(..., description="Agent's analysis response")
#     session_id: str = Field(..., description="Session ID")
#     tools_used: List[str] = Field(..., description="List of tools used")
#     intermediate_steps: List[Any] = Field(..., description="Intermediate processing steps")
#     raw_results: List[Any] = Field(..., description="Raw tool results")
#     language_info: Optional[Dict[str, Any]] = Field(None, description="Language processing information")

# class ToolInfo(BaseModel):
#     name: str
#     description: str
#     params: str

# class CapabilitiesResponse(BaseModel):
#     name: str
#     version: str
#     model: str
#     tools: List[ToolInfo]
#     max_iterations: int
#     supported_languages: List[str]
#     disclaimer: str

# class LanguageOption(BaseModel):
#     code: str = Field(..., description="Language code")
#     name: str = Field(..., description="Display name")
#     native_name: str = Field(..., description="Native language name")

# class SupportedLanguagesResponse(BaseModel):
#     total_languages: int = Field(..., description="Total number of supported languages")
#     languages: List[LanguageOption] = Field(..., description="List of supported language options")
#     default_input: str = Field(..., description="Default input language")
#     default_output: str = Field(..., description="Default output language")

# # New endpoint for language options
# @router.get("/languages", response_model=SupportedLanguagesResponse)
# async def get_supported_languages():
#     """Get all supported languages for frontend dropdowns."""
#     try:
#         if not language_detection_service.initialized:
#             language_detection_service.initialize()
            
#         language_options = language_detection_service.get_language_options_for_frontend()
#         return SupportedLanguagesResponse(**language_options)
#     except Exception as e:
#         logger.error(f"Error getting supported languages: {e}", exc_info=True)
#         # Fallback to basic response
#         return SupportedLanguagesResponse(
#             total_languages=1,
#             languages=[{"code": "en", "name": "English", "native_name": "English"}],
#             default_input="en",
#             default_output="en"
#         )

# @router.post("/chat", response_model=AgentChatResponse)
# async def agent_chat(req: AgentChatRequest):
#     """Enhanced agent chat with automatic language detection and translation."""
#     try:
#         # Initialize services
#         if not enhanced_agent_service.initialized:
#             await enhanced_agent_service.initialize()

#         # Language processing - only if language detection is available
#         language_info = None
#         input_lang = None
#         output_lang = None
        
#         try:
#             if not language_detection_service.initialized:
#                 language_detection_service.initialize()
                
#             # Only proceed with language processing if service is available
#             if language_detection_service.initialized:
#                 language_info = {}
                
#                 # Step 1: Detect input language if not provided or invalid
#                 if req.input_language and req.input_language.lower() not in ["string", "none", "", "null"]:
#                     # User provided a real language code, validate it's supported
#                     available_languages = language_detection_service.get_supported_languages()
#                     if req.input_language not in available_languages:
#                         raise HTTPException(
#                             status_code=status.HTTP_400_BAD_REQUEST,
#                             detail=f"Input language '{req.input_language}' is not supported. Available: {list(available_languages.keys())}"
#                         )
#                     detected_input = {
#                         "language": req.input_language,
#                         "confidence": 1.0,
#                         "method": "user_provided",
#                         "supported": True,
#                         "display_name": available_languages[req.input_language]
#                     }
#                 else:
#                     # Auto-detect input language (including when input_language is "string", None, or empty)
#                     detected_input = language_detection_service.detect_language(req.message)
                
#                 language_info["detected_input"] = detected_input
#                 input_lang = detected_input["language"]
                
#                 # Step 2: Determine output language
#                 if req.output_language and req.output_language.lower() not in ["string", "none", "", "null"]:
#                     # User provided a real output language, validate it's supported
#                     available_languages = language_detection_service.get_supported_languages()
#                     if req.output_language not in available_languages:
#                         raise HTTPException(
#                             status_code=status.HTTP_400_BAD_REQUEST,
#                             detail=f"Output language '{req.output_language}' is not supported. Available: {list(available_languages.keys())}"
#                         )
#                     output_lang = req.output_language
#                     output_method = "user_provided"
#                 else:
#                     # Auto-infer output language (including when output_language is "string", None, or empty)
#                     output_lang = language_detection_service.infer_output_language(
#                         req.message, 
#                         detected_input["language"]
#                     )
#                     output_method = "auto_inferred"
                
#                 language_info["target_output"] = {
#                     "language": output_lang,
#                     "method": output_method,
#                     "display_name": language_detection_service.get_supported_languages().get(output_lang, output_lang)
#                 }
                
#         except Exception as e:
#             logger.warning(f"Language processing failed, continuing without: {e}")
#             # Continue without language processing
#             pass
        
#         # Step 3: Process the request through enhanced agent service
#         result = await enhanced_agent_service.invoke(
#             message=req.message,
#             document_id=req.document_id or None,
#             session_id=req.session_id or None,
#             input_language=input_lang,
#             output_language=output_lang
#         )
        
#         session = result.get("session_id") or str(uuid.uuid4())
        
#         # Add language processing info to result if available
#         if language_info:
#             language_info["translation_performed"] = result.get("translation_performed", False)
#             language_info["processing_language"] = result.get("processing_language", "en")
        
#         return AgentChatResponse(
#             response=result["response"],
#             session_id=session,
#             tools_used=result["tools_used"],
#             intermediate_steps=result["intermediate_steps"],
#             raw_results=result["raw_results"],
#             language_info=language_info
#         )
        
#     except HTTPException:
#         raise
#     except Exception as e:
#         logger.error(f"Agent chat error: {e}", exc_info=True)
#         raise HTTPException(
#             status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
#             detail="The agent encountered an internal error. Please try again."
#         )

# @router.post("/upload-and-chat", response_model=UploadAndChatResponse)
# async def upload_and_chat(
#     file: UploadFile = File(...),
#     initial_message: str = Form("Please analyze this document"),
#     session_id: str = Form(""),
#     input_language: Optional[str] = Form(None),
#     output_language: Optional[str] = Form(None)
# ):
#     """Enhanced upload and chat with language detection and processing."""
#     try:
#         # Step 1: Upload to HuggingFace Hub
#         url = await upload_to_hf_hub(file)
#         if not url:
#             raise HTTPException(status_code=500, detail="Failed to upload document.")

#         # Step 2: Ingest into RAG pipeline
#         if not rag_service.initialized:
#             await rag_service.initialize()

#         document_id = await rag_service.ingest_document(url, file.filename)

#         # Step 3: Initialize services
#         if not enhanced_agent_service.initialized:
#             await enhanced_agent_service.initialize()

#         # Step 4: Language processing - only if available
#         language_info = None
#         input_lang = None
#         output_lang = None
        
#         try:
#             if not language_detection_service.initialized:
#                 language_detection_service.initialize()
                
#             if language_detection_service.initialized:
#                 language_info = {}
                
#                 # Detect input language if not provided or invalid
#                 if input_language and input_language.lower() not in ["string", "none", "", "null"]:
#                     available_languages = language_detection_service.get_supported_languages()
#                     if input_language not in available_languages:
#                         raise HTTPException(
#                             status_code=status.HTTP_400_BAD_REQUEST,
#                             detail=f"Input language '{input_language}' is not supported."
#                         )
#                     detected_input = {
#                         "language": input_language,
#                         "confidence": 1.0,
#                         "method": "user_provided",
#                         "supported": True,
#                         "display_name": available_languages[input_language]
#                     }
#                 else:
#                     # Auto-detect input language (including when input_language is "string", None, or empty)
#                     detected_input = language_detection_service.detect_language(initial_message)
                
#                 language_info["detected_input"] = detected_input
#                 input_lang = detected_input["language"]
                
#                 # Determine output language
#                 if output_language and output_language.lower() not in ["string", "none", "", "null"]:
#                     available_languages = language_detection_service.get_supported_languages()
#                     if output_language not in available_languages:
#                         raise HTTPException(
#                             status_code=status.HTTP_400_BAD_REQUEST,
#                             detail=f"Output language '{output_language}' is not supported."
#                         )
#                     output_lang = output_language
#                     output_method = "user_provided"
#                 else:
#                     # Auto-infer output language (including when output_language is "string", None, or empty)
#                     output_lang = language_detection_service.infer_output_language(
#                         initial_message, 
#                         detected_input["language"]
#                     )
#                     output_method = "auto_inferred"
                
#                 language_info["target_output"] = {
#                     "language": output_lang,
#                     "method": output_method,
#                     "display_name": language_detection_service.get_supported_languages().get(output_lang, output_lang)
#                 }
                
#         except Exception as e:
#             logger.warning(f"Language processing failed, continuing without: {e}")
#             pass

#         # Step 5: Process through enhanced agent service
#         result = await enhanced_agent_service.invoke(
#             message=initial_message,
#             document_id=document_id,
#             session_id=session_id,
#             input_language=input_lang,
#             output_language=output_lang
#         )

#         session = result.get("session_id") or str(uuid.uuid4())
        
#         # Add language processing info if available
#         if language_info:
#             language_info["translation_performed"] = result.get("translation_performed", False)
#             language_info["processing_language"] = result.get("processing_language", "en")
        
#         return UploadAndChatResponse(
#             document_id=document_id,
#             storage_url=url,
#             agent_response=result["response"],
#             session_id=session,
#             tools_used=result["tools_used"],
#             intermediate_steps=result["intermediate_steps"],
#             raw_results=result["raw_results"],
#             language_info=language_info
#         )

#     except HTTPException:
#         raise
#     except Exception as e:
#         logger.error(f"Upload and chat error: {e}", exc_info=True)
#         raise HTTPException(
#             status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
#             detail="The agent encountered an internal error. Please try again."
#         )

# # Enhanced capabilities endpoint
# @router.get("/capabilities", response_model=CapabilitiesResponse)
# async def get_capabilities():
#     """Get agent capabilities including supported languages."""
#     try:
#         if not enhanced_agent_service.initialized:
#             await enhanced_agent_service.initialize()
        
#         # Get base capabilities
#         capabilities = enhanced_agent_service.get_capabilities()
        
#         # Add language support information if available
#         try:
#             if not language_detection_service.initialized:
#                 language_detection_service.initialize()
            
#             if language_detection_service.initialized:
#                 available_languages = language_detection_service.get_supported_languages()
#                 capabilities["supported_languages"] = list(available_languages.keys())
#                 capabilities["language_features"] = {
#                     "auto_detection": True,
#                     "auto_translation": True,
#                     "multi_step_processing": True,
#                     "total_supported": len(available_languages)
#                 }
#         except Exception as e:
#             logger.warning(f"Could not add language features to capabilities: {e}")
#             # Keep original capabilities without language features
        
#         return capabilities
        
#     except Exception as e:
#         logger.error(f"Capabilities error: {e}", exc_info=True)
#         raise HTTPException(
#             status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
#             detail="Could not retrieve agent capabilities."
#         )

# # New endpoint for language detection only
# @router.post("/detect-language")
# async def detect_language(text: str):
#     """Detect language of input text without processing."""
#     try:
#         if not language_detection_service.initialized:
#             language_detection_service.initialize()
        
#         if not language_detection_service.initialized:
#             raise HTTPException(
#                 status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
#                 detail="Language detection service is not available."
#             )
        
#         detection_result = language_detection_service.detect_language(text)
        
#         # Also provide inferred output language
#         inferred_output = language_detection_service.infer_output_language(
#             text, detection_result["language"]
#         )
        
#         return {
#             "input_detection": detection_result,
#             "suggested_output": {
#                 "language": inferred_output,
#                 "display_name": language_detection_service.get_supported_languages().get(inferred_output, inferred_output)
#             }
#         }
        
#     except HTTPException:
#         raise
#     except Exception as e:
#         logger.error(f"Language detection error: {e}", exc_info=True)
#         raise HTTPException(
#             status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
#             detail="Could not detect language."
#         )