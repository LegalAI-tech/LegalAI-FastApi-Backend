from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    """
    Application settings loaded directly from environment variables
    (provided by Hugging Face Secrets in the deployment environment).
    """

    # --- Core Service Secrets ---
    GEMINI_API_KEY: str
    HF_SPACE_API_URL: str
    HF_SPACE_API_KEY: str

    # --- Hugging Face Storage Secrets ---
    # Used for uploading and storing original documents for free.
    HF_USERNAME: str      # Your Hugging Face username
    HF_WRITE_TOKEN: str   # An HF access token with 'write' permissions
    HF_STORAGE_REPO: str = "legal-doc-storage" # The name of your dataset repo

    # Translation Service Settings 
    SUPPORTED_LANGUAGES: str = "en,hi,bn,ur,mr,ta,te,es,fr,de"

    class Config:
        case_sensitive = True

settings = Settings()


