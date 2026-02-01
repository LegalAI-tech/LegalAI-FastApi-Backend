from typing import Dict, Any, List, Optional

from services.chatbot_service import get_chatbot_response


class GeneralChatAgent:
    """
    Agent responsible for general Indian legal conversation.
    Wraps existing chat_service logic WITHOUT modification.
    """

    name = "general_chat_agent"
    description = "Handles general Indian legal chat with persistent memory"

    async def run(self, context: Dict[str, Any]) -> Dict[str, Any]:

        query: str = context["query"]
        history: Optional[List[dict]] = context.get("history", [])
        previous_summary: Optional[str] = context.get("previous_summary", "")

        response_text, updated_summary = await get_chatbot_response(
            prompt=query,
            history=history,
            previous_summary=previous_summary
        )

        return {
            "agent": self.name,
            "type": "chat",
            "response": response_text,
            "updated_summary": updated_summary
        }
