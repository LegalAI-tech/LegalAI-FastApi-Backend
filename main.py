"""
Updated main.py with Enhanced Agent Service integration.
Maintains backward compatibility with existing endpoints while adding agent functionality.
"""

import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextual import asynccontextmanager

# Import existing routers
from routers import chatbot_router, translate_router, docgen_router, legal_router
# Import new agent router
from routers import agent_router

# Import existing services
from services.translate_service import startup_install_languages
from services.rag_service import rag_service
# Import new agent service
from services.enhanced_agent_service import enhanced_agent_service

from utils.logger import logger
            
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Enhanced lifespan manager that includes agent service initialization.
    Maintains existing initialization sequence and adds agent setup.
    """
    # Code to run ON STARTUP 
    logger.info("Application startup sequence initiated...")
    
    try:
        # 1. Initialize the Translation Service (existing)
        logger.info("Initializing translation service...")
        startup_install_languages()
        logger.info("Translation service initialized successfully")
        
        # 2. Initialize the RAG Service (existing)
        logger.info("Initializing RAG service...")
        await rag_service.initialize()
        logger.info("RAG service initialized successfully")
        
        # 3. Initialize the Enhanced Agent Service (new)
        logger.info("Initializing enhanced agent service...")
        await enhanced_agent_service.initialize()
        logger.info("Enhanced agent service initialized successfully")

        logger.info("🚀 All services initialized successfully. Application is ready!")
        
    except Exception as e:
        logger.error(f"CRITICAL: Service initialization failed: {e}")
        # Log the error but don't crash the application
        # Individual services have their own error handling
        logger.warning("Some services may not be fully available")
    
    yield
    
    # Code to run ON SHUTDOWN 
    logger.info("Application shutting down gracefully...")
    logger.info("Application shutdown complete.")


# Create the enhanced FastAPI application instance
app = FastAPI(
    title="Legal AI Assistant API with Nyay Mitra Agent",
    description="""
    A comprehensive Legal AI Assistant API featuring:
    
    **Core Services:**
    - Document analysis, classification, and RAG-based Q&A
    - Text translation between multiple languages  
    - Legal document generation from templates
    - General legal chatbot assistance
    
    **Enhanced AI Agent (Nyay Mitra):**
    - Intelligent multi-tool reasoning and workflow automation
    - Conversational interface with context awareness
    - Unified document upload and analysis workflows
    - Session-based conversation continuity
    
    **Key Features:**
    - Upload documents for instant AI analysis and insights
    - Ask complex questions that require multiple AI services
    - Generate legal documents with intelligent assistance
    - Translate legal content between supported languages
    - Get comprehensive document analysis and suggestions
    
    **Agent Capabilities:**
    The Nyay Mitra agent can intelligently combine multiple services to handle complex requests like:
    - "Analyze this contract and translate the key terms to Hindi"
    - "Generate a legal notice based on this case document"  
    - "What are the main issues in this document and what should I do next?"
    
    All AI services include appropriate legal disclaimers and are designed for informational purposes.
    """,
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

# --- Middleware Configuration ---
# Enhanced CORS configuration for better security
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict to your specific domains
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"], 
    allow_headers=["*"], 
    expose_headers=["*"]
)

# --- API Routers ---
# Common API prefix for versioning
api_prefix = "/api/v1"

# Include existing routers (maintaining backward compatibility)
app.include_router(chatbot_router.router, prefix=api_prefix, tags=["Legacy Chatbot"])
app.include_router(translate_router.router, prefix=api_prefix, tags=["Translation"])
app.include_router(docgen_router.router, prefix=api_prefix, tags=["Document Generation"])
app.include_router(legal_router.router, tags=["Document Processing"])

# Include new enhanced agent router
app.include_router(agent_router.router, tags=["AI Agent - Nyay Mitra"])

# --- Enhanced Root Endpoint ---
@app.get("/", tags=["Health Check"])
async def read_root():
    """
    Enhanced root endpoint with service status information.
    """
    logger.info("Health check endpoint accessed")
    
    # Check service statuses
    services_status = {
        "rag_service": rag_service.initialized,
        "translation_service": len(getattr(translate_service, '_INSTALLED_LANGUAGES', {})) > 0,
        "agent_service": enhanced_agent_service.initialized
    }
    
    return {
        "status": "ok",
        "message": "Welcome to the Enhanced Legal AI Assistant API with Nyay Mitra!",
        "version": "2.0.0",
        "services": services_status,
        "features": [
            "Document Analysis & Classification",
            "RAG-based Document Q&A", 
            "Multi-language Translation",
            "Legal Document Generation",
            "AI Agent with Multi-tool Reasoning",
            "Conversation Session Management",
            "Unified Upload & Analysis Workflows"
        ],
        "agent": {
            "name": "Nyay Mitra",
            "description": "Expert Legal AI Assistant from India",
            "available": enhanced_agent_service.initialized
        },
        "endpoints": {
            "agent_chat": "/api/v1/agent/chat",
            "agent_capabilities": "/api/v1/agent/capabilities", 
            "upload_and_chat": "/api/v1/agent/upload-and-chat",
            "documentation": "/docs",
            "alternative_docs": "/redoc"
        }
    }


# --- Additional Utility Endpoints ---
@app.get("/health", tags=["Health Check"])
async def health_check():
    """
    Detailed health check endpoint for monitoring and debugging.
    """
    try:
        from services.translate_service import _INSTALLED_LANGUAGES
        
        detailed_status = {
            "application": "healthy",
            "timestamp": __import__('datetime').datetime.utcnow().isoformat(),
            "services": {
                "rag_service": {
                    "initialized": rag_service.initialized,
                    "status": rag_service.get_indexing_status() if rag_service.initialized else "not_initialized"
                },
                "translation_service": {
                    "initialized": len(_INSTALLED_LANGUAGES) > 0,
                    "supported_languages": list(_INSTALLED_LANGUAGES.keys()) if _INSTALLED_LANGUAGES else []
                },
                "agent_service": {
                    "initialized": enhanced_agent_service.initialized,
                    "capabilities": enhanced_agent_service.get_capabilities() if enhanced_agent_service.initialized else {}
                }
            }
        }
        
        return detailed_status
        
    except Exception as e:
        logger.error(f"Health check error: {e}")
        return {
            "application": "degraded", 
            "error": str(e),
            "timestamp": __import__('datetime').datetime.utcnow().isoformat()
        }


@app.get("/api/v1/info", tags=["API Information"])
async def get_api_info():
    """
    Get comprehensive API information and available endpoints.
    """
    return {
        "api_name": "Legal AI Assistant API",
        "version": "2.0.0",
        "agent": {
            "name": "Nyay Mitra", 
            "description": "Expert Legal AI Assistant from India",
            "primary_endpoint": "/api/v1/agent/chat"
        },
        "available_endpoints": {
            "agent": {
                "chat": "POST /api/v1/agent/chat",
                "capabilities": "GET /api/v1/agent/capabilities",
                "upload_and_chat": "POST /api/v1/agent/upload-and-chat",
                "session_chat": "POST /api/v1/agent/session/{session_id}/chat",
                "health": "GET /api/v1/agent/health"
            },
            "legacy_services": {
                "general_chat": "POST /api/v1/chat",
                "rag_chat": "POST /api/v1/chat/rag", 
                "batch_rag": "POST /api/v1/chat/rag/batch",
                "document_info": "GET /api/v1/chat/rag/document/{document_id}/info",
                "translate": "POST /api/v1/translate",
                "translation_languages": "GET /api/v1/translate/languages",
                "generate_document": "POST /api/v1/generate-document",
                "document_templates": "GET /api/v1/generate-document/templates",
                "upload_process": "POST /document/upload-and-process",
                "document_suggestions": "POST /document/suggest"
            }
        },
        "migration_guide": {
            "note": "All legacy endpoints remain fully functional",
            "recommended": "Use /api/v1/agent/chat for new integrations - it provides intelligent routing to appropriate services",
            "benefits": "The agent endpoint offers conversational interface, multi-step reasoning, and automatic service selection"
        }
    }