from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from agents.language_detection_agent import LanguageDetectionAgent
from utils.logger import logger


router = APIRouter(prefix="/language", tags=["Language"])
language_detection_agent = LanguageDetectionAgent()


class LanguageDetectionRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        description="Text for language detection"
    )


class LanguageDetectionResponse(BaseModel):
    input_detection: dict
    suggested_output: dict


class SupportedLanguagesResponse(BaseModel):
    total_languages: int
    languages: list
    default_input: str
    default_output: str


@router.post(
    "/detect",
    response_model=LanguageDetectionResponse,
    summary="Detect language of input text"
)
async def detect_language(req: LanguageDetectionRequest):

    logger.info("Language detection request received")

    try:
        agent_result = await language_detection_agent.execute({
            "text": req.text
        })

        if agent_result["status"] != "success":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=agent_result["error"]
            )

        return agent_result["output"]

    except HTTPException:
        raise

    except Exception as e:
        logger.error(
            f"Language detection router error: {e}",
            exc_info=True
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Language detection failed"
        )


@router.get(
    "/languages",
    response_model=SupportedLanguagesResponse,
    summary="Get supported languages"
)
async def get_supported_languages():

    try:
        result = await language_detection_agent.get_language_options()

        return result

    except Exception as e:
        logger.error(
            f"Supported language fetch failed: {e}",
            exc_info=True
        )

        return SupportedLanguagesResponse(
            total_languages=1,
            languages=[
                {
                    "code": "en",
                    "name": "English",
                    "native_name": "English"
                }
            ],
            default_input="en",
            default_output="en"
        )