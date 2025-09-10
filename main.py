import os
import uuid
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from routers.agent_router import router as agent_router
from routers.chatbot_router import router as chatbot_router
from routers.translate_router import router as translate_router
from routers.docgen_router import router as docgen_router
from routers.legal_router import router as legal_router

from services.translate_service import startup_install_languages, _INSTALLED_LANGUAGES
from services.rag_service import rag_service
from services.enhanced_agent_service import enhanced_agent_service

from utils.logger import logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Application startup sequence initiated...")
    try:
        # Initialize translation service
        logger.info("Initializing translation service...")
        startup_install_languages()
        logger.info("Translation service initialized successfully")
        # Initialize RAG service
        logger.info("Initializing RAG service...")
        await rag_service.initialize()
        logger.info("RAG service initialized successfully")
        # Initialize enhanced agent service
        logger.info("Initializing enhanced agent service...")
        await enhanced_agent_service.initialize()
        logger.info("Enhanced agent service initialized successfully")
        logger.info("🚀 All services initialized successfully. Application is ready!")
    except Exception as e:
        logger.error(f"CRITICAL: Service initialization failed: {e}", exc_info=True)
        logger.warning("Some services may not be fully available")
    yield
    logger.info("Application shutting down gracefully...")
    logger.info("Application shutdown complete.")


app = FastAPI(
    title="Legal AI Assistant API with Nyay Mitra Agent",
    description="""
A comprehensive Legal AI Assistant API featuring Nyay Mitra, an expert AI agent for Indian legal matters.

**🤖 Nyay Mitra AI Agent:**
- Intelligent multi-tool reasoning and workflow automation
- Conversational interface with context awareness and session management
- Unified document upload and analysis workflows
- Seamless integration of multiple AI services

**🔧 Core Services:**
- Document analysis, classification, and RAG-based Q&A
- Text translation between multiple Indian and international languages  
- Legal document generation from customizable templates
- General legal assistance and guidance

**⚡ Advanced Features:**
- Upload documents for instant AI analysis and comprehensive insights
- Ask complex questions requiring multi-step reasoning
- Generate legal documents with intelligent data processing
- Translate legal content with context awareness
- Batch processing for multiple questions
- Session-based conversation continuity

**⚖️ Legal Compliance:**
All AI services include appropriate legal disclaimers and are designed for informational and educational purposes only.
Users are advised to consult qualified legal professionals for specific legal advice.
""",
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    contact={"name": "Nyay Mitra Legal AI", "email": "support@nyaymitra.ai"},
    license_info={"name": "MIT", "url": "https://opensource.org/licenses/MIT"},
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict to specific domains
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "HEAD", "PATCH"],
    allow_headers=["*"],
    expose_headers=["*"],
)

# Include routers
app.include_router(agent_router, tags=["🤖 Nyay Mitra AI Agent"])
api_prefix = "/api/v1"
app.include_router(chatbot_router, prefix=api_prefix, tags=["💬 Legacy Chatbot"])
app.include_router(translate_router, prefix=api_prefix, tags=["🌐 Translation Service"])
app.include_router(docgen_router, prefix=api_prefix, tags=["📄 Document Generation"])
app.include_router(legal_router, prefix=api_prefix, tags=["⚖️ Document Processing"])


@app.get("/", tags=["🏠 Home"])
async def read_root():
    logger.info("Root endpoint accessed - providing system overview")
    try:
        services_status = {
            "rag_service": {
                "initialized": rag_service.initialized,
                "status": rag_service.get_indexing_status() if rag_service.initialized else "not_initialized",
            },
            "translation_service": {
                "initialized": len(_INSTALLED_LANGUAGES) > 0,
                "supported_languages_count": len(_INSTALLED_LANGUAGES),
            },
            "agent_service": {
                "initialized": enhanced_agent_service.initialized,
                "tools_available": len(enhanced_agent_service.get_capabilities().get("tools", [])),
            },
        }
        all_healthy = all(
            svc.get("initialized", False) if isinstance(svc, dict) else svc
            for svc in services_status.values()
        )
        return {
            "status": "operational" if all_healthy else "partial",
            "message": "Welcome to the Enhanced Legal AI Assistant API with Nyay Mitra!",
            "version": "2.0.0",
            "timestamp": __import__("datetime").datetime.utcnow().isoformat(),
            "services": services_status,
            "agent": enhanced_agent_service.get_capabilities(),
            "quick_start": {
                "primary_endpoint": "/api/v1/agent/chat",
                "upload_and_analyze": "/api/v1/agent/upload-and-chat",
                "capabilities": "/api/v1/agent/capabilities",
                "documentation": "/docs",
            },
            "migration_info": {
                "legacy_endpoints": "All v1 endpoints remain fully functional",
                "recommendation": "Use /api/v1/agent/* endpoints for enhanced functionality",
            },
        }
    except Exception as e:
        logger.error(f"Error in root endpoint: {e}", exc_info=True)
        raise HTTPException(
            status_code=500, detail="Failed to generate system overview."
        )


@app.get("/health", tags=["🔍 Health Check"])
async def health_check():
    try:
        import datetime

        rag_status = (
            rag_service.get_indexing_status()
            if rag_service.initialized
            else {"initialized": False}
        )
        translation_details = {
            "languages_installed": len(_INSTALLED_LANGUAGES),
            "available_languages": list(_INSTALLED_LANGUAGES.keys()),
        }
        agent_cap = enhanced_agent_service.get_capabilities() if enhanced_agent_service.initialized else {}
        return {
            "overall_status": "healthy"
            if rag_service.initialized and enhanced_agent_service.initialized
            else "degraded",
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "services": {
                "rag_service": rag_status,
                "translation_service": translation_details,
                "agent_service": agent_cap,
            },
        }
    except Exception as e:
        logger.error(f"Health check error: {e}", exc_info=True)
        return {"overall_status": "error", "error": str(e)}


@app.get("/api/v1/info", tags=["📋 API Information"])
async def get_api_info():
    return {
        "api": {"name": "Legal AI Assistant API", "version": "2.0.0"},
        "agent": enhanced_agent_service.get_capabilities(),
        "legacy_endpoints": {
            "general_chat": "POST /api/v1/chat",
            "rag_chat": "POST /api/v1/chat/rag",
            # ... etc.
        },
    }
