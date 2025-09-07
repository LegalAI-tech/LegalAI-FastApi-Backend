import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from routers import chatbot_router, translate_router, docgen_router, legal_router
from services.translate_service import startup_install_languages
from services.rag_service import rag_service
from utils.logger import logger

# FIX: Set HuggingFace cache to writable directory
hf_cache_dir = "/tmp/hf_cache"
os.makedirs(hf_cache_dir, exist_ok=True)
os.environ["HF_HOME"] = hf_cache_dir
os.environ["HUGGINGFACE_HUB_CACHE"] = hf_cache_dir
            
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manages the application's startup and shutdown events. 
    """
    # Code to run ON STARTUP 
    logger.info("Application startup sequence initiated...")
    
    # 1. Initialize the Translation Service
    startup_install_languages()
    
    # 2. Initialize the RAG Service
    await rag_service.initialize()

    logger.info("All services initialized. Application is ready.")
    
    yield
    
    # Code to run ON SHUTDOWN 
    logger.info("Application shutdown.")

# Create the main FastAPI application instance, connecting the lifespan manager
app = FastAPI(
    title="Legal AI Assistant API",
    description="An API for document analysis, classification, RAG-based chat, translation, and document generation.",
    version="1.0.0",
    lifespan=lifespan
)

# --- Middleware Configuration ---
# Configure CORS to allow requests from your frontend.
# In production, you should restrict origins to your specific frontend domain.

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"], 
    allow_headers=["*"], 
)

# API Routers 
# Include all the modular routers with a common prefix for versioning.
api_prefix = "/api/v1"

app.include_router(chatbot_router.router, prefix=api_prefix)
app.include_router(translate_router.router, prefix=api_prefix)
app.include_router(docgen_router.router, prefix=api_prefix)
app.include_router(legal_router.router) 

# Root Endpoint for Health Checks 
@app.get("/", tags=["Health Check"])
async def read_root():
    """
    Root endpoint to check if the API is running.
    """
    logger.info("Health check endpoint was called.")
    return {"status": "ok", "message": "Welcome to the Legal AI Assistant API!"}

