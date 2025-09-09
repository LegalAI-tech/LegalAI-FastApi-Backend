"""
Updated main.py with Enhanced Agent Service integration.
Maintains backward compatibility with existing endpoints while adding comprehensive agent functionality.
"""

import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

# Import existing routers
from routers import chatbot_router, translate_router, docgen_router, legal_router
# Import new agent router
from routers import agent_router

# Import existing services
from services.translate_service import startup_install_languages, _INSTALLED_LANGUAGES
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
    
    **💡 Example Agent Interactions:**
    - "Analyze this contract and translate the key terms to Hindi"
    - "Generate a legal notice based on this case document"  
    - "What are the main issues in this document and what should I do next?"
    - "Compare these two agreements and summarize the differences"
    
    **⚖️ Legal Compliance:**
    All AI services include appropriate legal disclaimers and are designed for informational and educational purposes only.
    Users are advised to consult qualified legal professionals for specific legal advice.
    """,
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    contact={
        "name": "Nyay Mitra Legal AI",
        "email": "support@nyaymitra.ai",
    },
    license_info={
        "name": "MIT",
        "url": "https://opensource.org/licenses/MIT",
    }
)

# --- Middleware Configuration ---
# Enhanced CORS configuration for better security and functionality
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict to specific domains
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "HEAD", "PATCH"], 
    allow_headers=["*"], 
    expose_headers=["*"]
)

# --- API Routers ---
# Common API prefix for versioning
api_prefix = "/api/v1"

# Include new enhanced agent router (primary interface)
app.include_router(agent_router.router, tags=["🤖 Nyay Mitra AI Agent"])

# Include existing routers (maintaining backward compatibility)
app.include_router(chatbot_router.router, prefix=api_prefix, tags=["💬 Legacy Chatbot"])
app.include_router(translate_router.router, prefix=api_prefix, tags=["🌐 Translation Service"])
app.include_router(docgen_router.router, prefix=api_prefix, tags=["📄 Document Generation"])
app.include_router(legal_router.router, tags=["⚖️ Document Processing"])

# --- Enhanced Root Endpoint ---
@app.get("/", tags=["🏠 Home"])
async def read_root():
    """
    Enhanced root endpoint with comprehensive service and agent status information.
    """
    logger.info("Root endpoint accessed - providing system overview")
    
    try:
        # Check service statuses
        services_status = {
            "rag_service": {
                "initialized": rag_service.initialized,
                "status": rag_service.get_indexing_status() if rag_service.initialized else "not_initialized"
            },
            "translation_service": {
                "initialized": len(_INSTALLED_LANGUAGES) > 0,
                "supported_languages_count": len(_INSTALLED_LANGUAGES)
            },
            "agent_service": {
                "initialized": enhanced_agent_service.initialized,
                "tools_available": len(enhanced_agent_service.tools) if enhanced_agent_service.initialized else 0
            }
        }
        
        # Determine overall system health
        all_services_healthy = all(
            service.get("initialized", False) if isinstance(service, dict) else service
            for service in services_status.values()
        )
        
        return {
            "status": "operational" if all_services_healthy else "partial",
            "message": "Welcome to the Enhanced Legal AI Assistant API with Nyay Mitra!",
            "version": "2.0.0",
            "timestamp": __import__('datetime').datetime.utcnow().isoformat(),
            "services": services_status,
            "agent": {
                "name": "Nyay Mitra",
                "description": "Expert Legal AI Assistant specialized in Indian Law",
                "available": enhanced_agent_service.initialized,
                "capabilities": [
                    "Document Analysis & Summarization",
                    "Multi-language Translation", 
                    "Legal Document Generation",
                    "RAG-based Question Answering",
                    "Batch Question Processing",
                    "Session Management",
                    "Multi-tool Workflow Automation"
                ]
            },
            "quick_start": {
                "primary_endpoint": "/api/v1/agent/chat",
                "upload_and_analyze": "/api/v1/agent/upload-and-chat", 
                "batch_questions": "/api/v1/agent/batch-chat",
                "capabilities": "/api/v1/agent/capabilities",
                "documentation": "/docs"
            },
            "migration_info": {
                "legacy_endpoints": "All v1 endpoints remain fully functional",
                "recommendation": "Use /api/v1/agent/* endpoints for enhanced functionality"
            }
        }
        
    except Exception as e:
        logger.error(f"Error in root endpoint: {e}")
        return {
            "status": "error",
            "message": "System status check failed",
            "error": str(e),
            "timestamp": __import__('datetime').datetime.utcnow().isoformat()
        }


# --- Enhanced Health Check Endpoints ---
@app.get("/health", tags=["🔍 Health Check"])
async def health_check():
    """
    Comprehensive health check endpoint for monitoring, debugging, and system status.
    """
    try:
        import datetime
        
        # Gather detailed service information
        rag_status = "unknown"
        rag_details = {}
        if rag_service.initialized:
            try:
                rag_status = rag_service.get_indexing_status()
                rag_details = {
                    "vector_store_ready": hasattr(rag_service, 'vector_store') and rag_service.vector_store is not None,
                    "embeddings_ready": hasattr(rag_service, 'embeddings') and rag_service.embeddings is not None
                }
            except Exception as e:
                rag_status = f"error: {str(e)}"
        
        # Translation service details
        translation_details = {
            "languages_installed": len(_INSTALLED_LANGUAGES),
            "available_languages": list(_INSTALLED_LANGUAGES.keys())[:10] if _INSTALLED_LANGUAGES else []
        }
        
        # Agent service details
        agent_details = {}
        if enhanced_agent_service.initialized:
            try:
                capabilities = enhanced_agent_service.get_capabilities()
                agent_details = {
                    "tools_count": len(enhanced_agent_service.tools),
                    "model": capabilities.get("model", "unknown"),
                    "tools": [tool.name for tool in enhanced_agent_service.tools]
                }
            except Exception as e:
                agent_details = {"error": str(e)}
        
        # Overall system health assessment
        critical_services = [
            rag_service.initialized,
            len(_INSTALLED_LANGUAGES) > 0,
            enhanced_agent_service.initialized
        ]
        
        health_status = "healthy" if all(critical_services) else "degraded"
        
        detailed_status = {
            "overall_status": health_status,
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "uptime": "Available since startup", # You could implement actual uptime tracking
            "services": {
                "rag_service": {
                    "initialized": rag_service.initialized,
                    "status": rag_status,
                    "details": rag_details
                },
                "translation_service": {
                    "initialized": len(_INSTALLED_LANGUAGES) > 0,
                    "status": "active" if len(_INSTALLED_LANGUAGES) > 0 else "inactive",
                    "details": translation_details
                },
                "agent_service": {
                    "initialized": enhanced_agent_service.initialized,
                    "status": "active" if enhanced_agent_service.initialized else "inactive", 
                    "details": agent_details
                }
            },
            "system_info": {
                "python_version": __import__('sys').version.split()[0],
                "fastapi_version": __import__('fastapi').__version__
            }
        }
        
        return detailed_status
        
    except Exception as e:
        logger.error(f"Health check error: {e}")
        return {
            "overall_status": "error", 
            "error": str(e),
            "timestamp": __import__('datetime').datetime.utcnow().isoformat(),
            "message": "Health check encountered an internal error"
        }


@app.get("/api/v1/info", tags=["📋 API Information"])
async def get_api_info():
    """
    Comprehensive API information including all available endpoints and migration guidance.
    """
    return {
        "api": {
            "name": "Legal AI Assistant API", 
            "version": "2.0.0",
            "description": "Comprehensive legal AI services with intelligent agent interface"
        },
        "agent": {
            "name": "Nyay Mitra", 
            "description": "Expert Legal AI Assistant specialized in Indian Law",
            "primary_endpoint": "/api/v1/agent/chat",
            "features": [
                "Conversational Interface",
                "Multi-tool Integration", 
                "Session Management",
                "Document Upload & Analysis",
                "Batch Processing",
                "Workflow Automation"
            ]
        },
        "endpoints": {
            "agent_services": {
                "description": "Primary intelligent agent interface (recommended)",
                "endpoints": {
                    "chat": "POST /api/v1/agent/chat",
                    "capabilities": "GET /api/v1/agent/capabilities",
                    "upload_and_chat": "POST /api/v1/agent/upload-and-chat",
                    "batch_chat": "POST /api/v1/agent/batch-chat",
                    "translate": "POST /api/v1/agent/translate",
                    "generate_document": "POST /api/v1/agent/generate-document",
                    "templates": "GET /api/v1/agent/templates",
                    "languages": "GET /api/v1/agent/languages",
                    "health": "GET /api/v1/agent/health"
                }
            },
            "legacy_services": {
                "description": "Direct service access (maintained for backward compatibility)",
                "endpoints": {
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
            "system": {
                "description": "System information and health monitoring",
                "endpoints": {
                    "root": "GET /",
                    "health": "GET /health",
                    "api_info": "GET /api/v1/info",
                    "documentation": "GET /docs",
                    "redoc": "GET /redoc"
                }
            }
        },
        "migration_guide": {
            "status": "All legacy endpoints remain fully functional",
            "recommendation": {
                "new_projects": "Use /api/v1/agent/* endpoints for full functionality",
                "existing_projects": "Gradual migration recommended - agent endpoints provide enhanced capabilities",
                "benefits": [
                    "Intelligent service routing",
                    "Conversational interface", 
                    "Multi-step reasoning",
                    "Session continuity",
                    "Unified workflows"
                ]
            },
            "compatibility": "100% backward compatible - no breaking changes"
        },
        "usage_examples": {
            "simple_chat": {
                "endpoint": "POST /api/v1/agent/chat",
                "body": {
                    "message": "What is a legal notice?",
                    "session_id": "optional-session-id"
                }
            },
            "document_analysis": {
                "endpoint": "POST /api/v1/agent/upload-and-chat", 
                "description": "Upload document and get instant analysis"
            },
            "batch_questions": {
                "endpoint": "POST /api/v1/agent/batch-chat",
                "body": {
                    "questions": ["What is this document about?", "What are the key terms?"],
                    "document_id": "document-uuid"
                }
            }
        }
    }


@app.get("/api/v1/status", tags=["📊 System Status"])
async def get_system_status():
    """
    Quick system status endpoint for monitoring and load balancers.
    """
    try:
        # Quick health checks
        services_ok = [
            rag_service.initialized,
            len(_INSTALLED_LANGUAGES) > 0,
            enhanced_agent_service.initialized
        ]
        
        status = "ok" if all(services_ok) else "degraded"
        
        return {
            "status": status,
            "services": {
                "rag": rag_service.initialized,
                "translation": len(_INSTALLED_LANGUAGES) > 0,
                "agent": enhanced_agent_service.initialized
            },
            "timestamp": __import__('datetime').datetime.utcnow().isoformat()
        }
        
    except Exception:
        return {
            "status": "error",
            "timestamp": __import__('datetime').datetime.utcnow().isoformat()
        }


# --- Error Handlers ---
@app.exception_handler(404)
async def not_found_handler(request, exc):
    """Custom 404 handler with helpful information."""
    return {
        "error": "Endpoint not found",
        "message": "The requested endpoint does not exist",
        "suggestion": "Check /api/v1/info for available endpoints",
        "documentation": "/docs"
    }


@app.exception_handler(500)
async def internal_error_handler(request, exc):
    """Custom 500 handler with helpful information."""
    logger.error(f"Internal server error: {str(exc)}")
    return {
        "error": "Internal server error",
        "message": "An unexpected error occurred",
        "suggestion": "Check /health for system status or try again later"
    }


# --- Startup Event (Alternative to lifespan for older FastAPI versions) ---
@app.on_event("startup")
async def startup_event():
    """
    Backup startup event handler for compatibility.
    The lifespan context manager is preferred in newer versions.
    """
    logger.info("Backup startup event triggered")


@app.on_event("shutdown") 
async def shutdown_event():
    """
    Backup shutdown event handler for compatibility.
    """
    logger.info("Backup shutdown event triggered")