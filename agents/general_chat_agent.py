from typing import Dict, Any, List

from services.chatbot_service import get_chatbot_response
from utils.logger import logger

class GeneralChatAgent:
    """
    Agent responsible for general Indian legal conversation.
    Wraps existing chat_service logic WITHOUT modification.
    """

    name = "general_chat_agent"
    description = "Handles general Indian legal chat with persistent memory"

    async def run(self, context: Dict[str, Any]) -> Dict[str, Any]:

        query = context.get("query")
        history: List[dict] = context.get("history") or []
        previous_summary: str = context.get("previous_summary") or ""

        if not query:
            return {
                "agent": self.name,
                "type": "chat",
                "status": "error",
                "error": "Missing query in context",
            }

        try:
            response_text, updated_summary = await get_chatbot_response(
                prompt=query,
                history=history,
                previous_summary=previous_summary,
                config=context.get("config"),
                user_role=context.get("user_role"),
            )

            return {
                "agent": self.name,
                "type": "chat",
                "status": "success",
                "response": response_text,
                "updated_summary": updated_summary,
            }

        except Exception:
            logger.error("GeneralChatAgent failed", exc_info=True)

            return {
                "agent": self.name,
                "type": "chat",
                "status": "error",
                "error": "Chat generation failed",
            }