from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field
from services.translate_service import translate_text, _INSTALLED_LANGUAGES
from utils.logger import logger
from utils.config import settings

router = APIRouter()

class TranslateRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        description="The text content to be translated."
    )
    source_lang: str = Field(
        "en",
        min_length=2,
        max_length=3, 
        description="Source language code (e.g., 'en' for English, 'hi' for Hindi)."
    )
    target_lang: str = Field(
        "hi",
        min_length=2,
        max_length=3,
        description="Target language code (e.g., 'hi' for Hindi)."
    )

class TranslateResponse(BaseModel):
    translated_text: str = Field(..., description="The resulting translated text.")

class SupportedLanguagesResponse(BaseModel):
    supported_languages: list[str] = Field(..., description="A list of supported language codes.")


# API Endpoints 

@router.get(
    "/translate/languages",
    response_model=SupportedLanguagesResponse,
    tags=["Translation"],
    summary="Get list of supported translation languages",
    description="Returns a list of language codes for which the server has successfully loaded translation models."
)
async def get_supported_languages():
    """
    Provides a list of currently active and supported language codes.
    A frontend can use this endpoint to dynamically populate language selection dropdowns.
    """
    return SupportedLanguagesResponse(
        supported_languages=list(_INSTALLED_LANGUAGES.keys())
    )

@router.post(
    "/translate",
    response_model=TranslateResponse,
    tags=["Translation"],
    summary="Translate text between any two supported languages",
    description=f"""
Uses a self-hosted Argos Translate engine to translate text between any two supported languages,
using English as a bridge language if necessary.

The available languages are configured on the server.
You can get a live list from the `/translate/languages` endpoint.

Currently configured languages in settings: **{settings.SUPPORTED_LANGUAGES}**
    """
)
async def handle_translation(request: TranslateRequest):
    """
    Handles translation requests by calling the translation service.
    """
    logger.info(f"Received translation request from {request.source_lang} to {request.target_lang}.")
    try:
        translated = translate_text(
            text=request.text,
            source_lang=request.source_lang,
            target_lang=request.target_lang
        )

        if "Error:" in translated:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=translated
            )

        return TranslateResponse(translated_text=translated)

    except Exception as e:
        logger.error(f"An unexpected error occurred in the translation endpoint: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred while processing the translation."
        )

