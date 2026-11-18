from pydantic_settings import BaseSettings

class Settings(BaseSettings):

    GEMINI_API_KEY: str
    HF_SPACE_API_URL: str
    HF_SPACE_API_KEY: str

    HF_USERNAME: str      
    HF_WRITE_TOKEN: str   
    HF_STORAGE_REPO: str = "legal-doc-storage" 

    SUPPORTED_LANGUAGES: str = "en,hi,fr,ur,tam,bn,gu,kn,ml,te"

    # Shared with the Node backend, which signs a short-lived JWT for every call.
    # Requests are rejected while this is unset.
    PYTHON_BACKEND_SECRETKEY: str = ""

    # Comma-separated browser origins. Empty means no CORS: only Node calls this service.
    CORS_ALLOW_ORIGINS: str = ""

    ENABLE_API_DOCS: bool = False
    ENABLE_RAG_TESTER: bool = False

    # Langfuse tracing turns on only when all three are set (see utils/tracing.py).
    # Use a self-hosted instance: traces contain full prompts and client documents.
    LANGFUSE_PUBLIC_KEY: str = ""
    LANGFUSE_SECRET_KEY: str = ""
    LANGFUSE_BASE_URL: str = ""

    class Config:
        case_sensitive = True

settings = Settings()


