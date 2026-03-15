from typing import Dict, Any, Optional

from services.language_detection_service import (
    language_detection_service
)
from utils.logger import logger


class LanguageDetectionAgent:
    """
    Thin agent wrapper around LanguageDetectionService.

    Responsibilities:
    - Provide orchestrator-compatible interface
    - Standardize outputs
    - Respect user-provided languages
    """

    AGENT_NAME = "language_detection"

    def _success(self, output: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "status": "success",
            "agent": self.AGENT_NAME,
            "output": output
        }

    def _error(self, message: str) -> Dict[str, Any]:
        return {
            "status": "error",
            "agent": self.AGENT_NAME,
            "error": message
        }

    async def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Language detection execution entrypoint.
        """

        text: Optional[str] = params.get("text")
        input_language: Optional[str] = params.get("input_language")
        output_language: Optional[str] = params.get("output_language")

        if not isinstance(text, str) or not text.strip():
            return self._error("Text is required for language detection")

        try:

            logger.info("[LanguageDetectionAgent] Running language processing")

            # Initialize service
            if not language_detection_service.initialized:
                language_detection_service.initialize()

            # STEP 1 — Input language
            if input_language:
                detected_language = input_language
                detection_metadata = {
                    "language": input_language,
                    "method": "user_provided",
                    "confidence": 1.0
                }
            else:
                detection_metadata = (
                    language_detection_service.detect_language(text)
                )
                detected_language = detection_metadata["language"]

            # STEP 2 — Output language
            if output_language:
                inferred_output_language = output_language
                output_method = "user_provided"
            else:
                inferred_output_language = (
                    language_detection_service.infer_output_language(
                        text,
                        detected_language
                    )
                )
                output_method = "auto_inferred"

            return self._success({
                "detected_language": detected_language,
                "detection_metadata": detection_metadata,
                "output_language": inferred_output_language,
                "output_method": output_method
            })

        except Exception:

            logger.error(
                "Language detection agent failure",
                exc_info=True
            )

            return self._error(
                "Language detection failed"
            )

    async def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        return await self.execute(context)