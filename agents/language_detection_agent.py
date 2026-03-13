from multiprocessing import context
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
    - Handle safety boundaries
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

    async def execute(
        self,
        params: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Language detection execution entrypoint.
        """

        text: Optional[str] = params.get("text")

        if not isinstance(text, str) or not text.strip():
            return self._error("Text is required for language detection")

        try:
            logger.info("[LanguageDetectionAgent] Detecting language")

            detection_result = (
                language_detection_service.detect_language(text)
            )

            return self._success(detection_result)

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

