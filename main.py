import asyncio
import datetime
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from routers.agent_router import router as agent_router
from routers.chatbot_router import router as chatbot_router
from routers.translate_router import router as translate_router
from routers.language_detection_router import router as language_detection_router
from routers.docgen_router import router as docgen_router
from routers.rag_tester_router import router as rag_test_router
from routers.documents_router import router as documents_router

from services.translate_service import startup_install_languages, _INSTALLED_LANGUAGES
from services.rag_service import rag_service
from services.language_detection_service import language_detection_service

from utils.auth import check_secret_configuration, require_internal_auth
from utils.config import settings
from utils.logger import logger
from utils.request_context import request_id_middleware
from utils.tracing import check_tracing_configuration, shutdown_tracing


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

    check_secret_configuration()
    check_tracing_configuration()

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

    shutdown_tracing()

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
    docs_url="/docs" if settings.ENABLE_API_DOCS else None,
    redoc_url="/redoc" if settings.ENABLE_API_DOCS else None,
    openapi_url="/openapi.json" if settings.ENABLE_API_DOCS else None,
    contact={
        "name": "Nyay Mitra Legal AI",
        "email": "tejasviaryan225@gmail.com"
    },
    license_info={
        "name": "MIT",
        "url": "https://opensource.org/licenses/MIT"
    }
)

# Only the Node backend should call this service, so browsers get no CORS
# access unless origins are configured explicitly.
cors_origins = [o.strip() for o in settings.CORS_ALLOW_ORIGINS.split(",") if o.strip()]

if cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type", "X-Request-Id"],
    )

# Request ID for logs, tracing and the X-Request-Id response header
app.middleware("http")(request_id_middleware)

API_PREFIX = "/api/v3"

# Every API route requires the Node backend's signed service token.
# "/" and "/health" stay public for platform health checks.
protected = [Depends(require_internal_auth)]

app.include_router(agent_router,             prefix=API_PREFIX, tags=["Agent Orchestrator"],  dependencies=protected)
app.include_router(language_detection_router, prefix=API_PREFIX, tags=["Language Detection"], dependencies=protected)
app.include_router(chatbot_router,           prefix=API_PREFIX, tags=["Legacy Chatbot"],      dependencies=protected)
app.include_router(translate_router,         prefix=API_PREFIX, tags=["Translation"],         dependencies=protected)
app.include_router(docgen_router,            prefix=API_PREFIX, tags=["Document Generation"], dependencies=protected)
app.include_router(documents_router,         prefix=API_PREFIX, tags=["Document Ownership"],  dependencies=protected)

if settings.ENABLE_RAG_TESTER:
    app.include_router(rag_test_router,      prefix=API_PREFIX, tags=["RAG Testing"],         dependencies=protected)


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