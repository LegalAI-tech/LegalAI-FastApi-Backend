import asyncio
import datetime
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from routers.agent_router import router as agent_router
from routers.chatbot_router import router as chatbot_router
from routers.translate_router import router as translate_router
from routers.language_detection_router import router as language_detection_router
from routers.docgen_router import router as docgen_router
from routers.rag_tester_router import router as rag_test_router

from services.translate_service import startup_install_languages, _INSTALLED_LANGUAGES
from services.rag_service import rag_service
from services.language_detection_service import language_detection_service

from utils.logger import logger


async def _background_reindex():
    try:
        logger.info("Starting background re-indexing from HF Hub")
        await rag_service._reindex_from_hub()
        logger.info("Background re-indexing completed")
    except Exception:
        logger.error("Background re-indexing failed", exc_info=True)


@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Application startup initiated")

    try:

        logger.info("Initializing translation service")
        startup_install_languages()

        logger.info("Initializing language detection service")
        language_detection_service.initialize()

        logger.info("Initializing RAG service")
        await rag_service.initialize()

        # Re-index documents from HF Hub in background
        # Does not block startup — server is ready immediately
        asyncio.create_task(_background_reindex())

        logger.info("All services initialized successfully")

    except Exception:
        logger.error("Startup initialization failed", exc_info=True)

    yield

    logger.info("Application shutdown complete")


app = FastAPI(
    title="Nyay Mitra Legal AI Assistant",
    description="""
Nyay Mitra is an AI-powered legal assistant designed for Indian law.

Core capabilities:
- Agentic reasoning via LangGraph
- Document upload and analysis
- RAG-based legal Q&A
- Legal document generation
- Multilingual support
""",
    version="3.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    contact={
        "name": "Nyay Mitra Legal AI",
        "email": "tejasviaryan225@gmail.com"
    },
    license_info={
        "name": "MIT",
        "url": "https://opensource.org/licenses/MIT"
    }
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

API_PREFIX = "/api/v3"

app.include_router(agent_router,             prefix=API_PREFIX, tags=["Agent Orchestrator"])
app.include_router(language_detection_router, prefix=API_PREFIX, tags=["Language Detection"])
app.include_router(chatbot_router,           prefix=API_PREFIX, tags=["Legacy Chatbot"])
app.include_router(translate_router,         prefix=API_PREFIX, tags=["Translation"])
app.include_router(docgen_router,            prefix=API_PREFIX, tags=["Document Generation"])
app.include_router(rag_test_router,          prefix=API_PREFIX, tags=["RAG Testing"])


@app.get("/", tags=["System"])
async def root():

    logger.info("Root endpoint accessed")

    try:

        services_status = {
            "rag_service": {
                "initialized": rag_service.initialized,
                "index_status": rag_service.get_indexing_status()
                if rag_service.initialized else "not_initialized"
            },
            "translation_service": {
                "initialized": len(_INSTALLED_LANGUAGES) > 0,
                "languages_installed": len(_INSTALLED_LANGUAGES)
            },
            "language_detection_service": {
                "initialized": language_detection_service.initialized,
                "supported_languages": len(
                    language_detection_service.get_supported_languages()
                )
            }
        }

        system_ok = all(service["initialized"] for service in services_status.values())

        return {
            "status": "operational" if system_ok else "degraded",
            "service": "Nyay Mitra Legal AI",
            "version": app.version,
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "services": services_status,
            "primary_endpoints": {
                "agent_chat": "/api/v3/agent/chat",
                "upload_and_chat": "/api/v3/agent/upload-and-chat",
                "language_detection": "/api/v3/language-detection/detect",
                "documentation": "/docs",
                "health_check": "/health"
            }
        }

    except Exception:
        logger.error("Failed to generate root response", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="Failed to generate system overview"
        )


@app.get("/health", tags=["System"])
async def health_check():

    try:

        services_health = {
            "rag_service": rag_service.initialized,
            "translation_service": len(_INSTALLED_LANGUAGES) > 0,
            "language_detection_service": language_detection_service.initialized
        }

        overall_health = all(services_health.values())

        return {
            "status": "healthy" if overall_health else "degraded",
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "services": {
                "rag_service": {
                    "status": "healthy" if rag_service.initialized else "unhealthy",
                    "details": rag_service.get_indexing_status()
                    if rag_service.initialized else "not_initialized"
                },
                "translation_service": {
                    "status": "healthy"
                    if services_health["translation_service"] else "unhealthy",
                    "details": f"{len(_INSTALLED_LANGUAGES)} languages installed"
                },
                "language_detection_service": {
                    "status": "healthy"
                    if services_health["language_detection_service"] else "unhealthy",
                    "details": f"{len(language_detection_service.get_supported_languages())} languages supported"
                }
            }
        }

    except Exception as e:

        logger.error("Health check failed", exc_info=True)

        return {
            "status": "error",
            "error": str(e)
        }