from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any

from agents.language_detection_agent import LanguageDetectionAgent
from utils.logger import logger


router = APIRouter(prefix="/language")

language_agent = LanguageDetectionAgent()


class DetectLanguageRequest(BaseModel):
    text: str = Field(..., description="Text for language detection")
    input_language: Optional[str] = Field(
        None, description="Optional user-selected input language"
    )
    output_language: Optional[str] = Field(
        None, description="Optional user-selected output language"
    )


class DetectLanguageResponse(BaseModel):
    detected_language: str
    output_language: str
    detection_metadata: Optional[Dict[str, Any]] = None
    output_method: Optional[str] = None


@router.post(
    "/detect",
    response_model=DetectLanguageResponse,
    summary="Detect language and infer output language"
)
async def detect_language(req: DetectLanguageRequest):
    """
    Direct endpoint for language detection.
    Used by frontend debounce detection or dropdown logic.
    """

    try:

        logger.info(
            f"Language detection request received: '{req.text[:50]}...'"
        )

        result = await language_agent.run({
            "text": req.text,
            "input_language": req.input_language,
            "output_language": req.output_language
        })

        if result["status"] != "success":
            raise RuntimeError(result.get("error"))

        output = result["output"]

        return DetectLanguageResponse(
            detected_language=output["detected_language"],
            output_language=output["output_language"],
            detection_metadata=output.get("detection_metadata"),
            output_method=output.get("output_method")
        )

    except Exception as e:

        logger.error("Language detection route failure", exc_info=True)

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Language detection failed"
        )