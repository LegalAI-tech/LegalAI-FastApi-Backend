from pydantic_settings import BaseSettings

class Settings(BaseSettings):

    GEMINI_API_KEY: str
    HF_SPACE_API_URL: str
    HF_SPACE_API_KEY: str

    HF_USERNAME: str      
    HF_WRITE_TOKEN: str   
    HF_STORAGE_REPO: str = "legal-doc-storage" 

    SUPPORTED_LANGUAGES: str = "en,hi,fr,ur,tam,bn,gu,kn,ml,te"

    class Config:
        case_sensitive = True

settings = Settings()


