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

class LanguageOption(BaseModel):
    code: str = Field(..., description="Language code")
    name: str = Field(..., description="Display name")
    native_name: str = Field(..., description="Native language name")

class SupportedLanguagesResponse(BaseModel):
    total_languages: int = Field(..., description="Total number of supported languages")
    languages: List[LanguageOption] = Field(..., description="List of supported language options")
    default_input: str = Field(..., description="Default input language")
    default_output: str = Field(..., description="Default output language")

# New endpoint for language options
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
    """Enhanced upload and chat with language detection and processing."""
    try:
        # Step 1: Upload to HuggingFace Hub
        url = await upload_to_hf_hub(file)
        if not url:
            raise HTTPException(status_code=500, detail="Failed to upload document.")

        # Step 2: Ingest into RAG pipeline
        if not rag_service.initialized:
            await rag_service.initialize()

        document_id = await rag_service.ingest_document(url, file.filename)

        # Step 3: Initialize services
        if not enhanced_agent_service.initialized:
            await enhanced_agent_service.initialize()

        # Step 4: Language processing - only if available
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

        # Step 5: Process through enhanced agent service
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
            language_info=language_info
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
    """Get agent capabilities including supported languages."""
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