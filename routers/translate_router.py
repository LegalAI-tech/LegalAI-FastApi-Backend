from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from agents.translation_agent import TranslationAgent
from services.translate_service import _INSTALLED_LANGUAGES  
from utils.logger import logger
from utils.config import settings

router = APIRouter()
translation_agent = TranslationAgent()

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
        description="Source language code."
    )
    target_lang: str = Field(
        "hi",
        min_length=2,
        max_length=3,
        description="Target language code."
    )


class TranslateResponse(BaseModel):
    translated_text: str = Field(...)


class SupportedLanguagesResponse(BaseModel):
    supported_languages: list[str] = Field(...)


@router.get(
    "/translate/languages",
    response_model=SupportedLanguagesResponse,
    summary="Get supported translation languages",
    description="Returns languages with loaded translation models."
)
async def get_supported_languages():

    return SupportedLanguagesResponse(
        supported_languages=list(_INSTALLED_LANGUAGES.keys())
    )


@router.post(
    "/translate",
    response_model=TranslateResponse,
    summary="Translate text via translation agent",
    description=f"""
Uses the translation agent pipeline (retry + fallback + chunking).

Configured languages: **{settings.SUPPORTED_LANGUAGES}**
"""
)
async def handle_translation(request: TranslateRequest):

    logger.info(
        f"Received translation request "
        f"{request.source_lang} → {request.target_lang}"
    )

    try:

        # -------- Agent execution --------

        agent_result = await translation_agent.execute({
            "text": request.text,
            "source_lang": request.source_lang,
            "target_lang": request.target_lang
        })

        # -------- Success --------

        if agent_result["status"] == "success":

            return TranslateResponse(
                translated_text=agent_result["output"]
            )

        # -------- Agent-level error --------

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error": agent_result["error"],
                "fallback": agent_result.get("fallback")
            }
        )

    except HTTPException:
        raise

    except Exception as e:

        logger.error(
            f"Unexpected router failure: {e}",
            exc_info=True
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal translation error"
        )
