import os
import asyncio
from typing import Optional, List
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser

from prompts.chat import MAIN_CHAT_PROMPT, ROLLING_SUMMARY_PROMPT
from prompts.shared import audience_guidance, today
from utils.config import settings
from utils.logger import logger

os.environ["GOOGLE_API_KEY"] = settings.GEMINI_API_KEY

chat_llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.5
)

summary_llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.0
)


summary_chain = ROLLING_SUMMARY_PROMPT | summary_llm | StrOutputParser()


chat_chain = MAIN_CHAT_PROMPT | chat_llm | StrOutputParser()


def normalize_history(history: List[dict]) -> List[dict]:
    cleaned = []
    for msg in history:
        role = msg.get("role", "").lower()
        content = msg.get("content", "")
        if not content:
            continue
        cleaned.append({"role": role, "content": content})
    return cleaned


async def _update_rolling_summary(
    new_message: str,
    previous_summary: str,
    config: Optional[dict] = None
) -> str:
    try:
        updated = await summary_chain.ainvoke({
            "previous_summary": previous_summary or "No prior conversation.",
            "new_message": new_message
        }, config=config)
        return updated.strip()
    except Exception as e:
        logger.error(f"Summary update failed: {e}")
        return previous_summary or ""


async def get_chatbot_response(
    prompt: str,
    history: Optional[List[dict]] = None,
    previous_summary: Optional[str] = None,
    config: Optional[dict] = None,
    user_role: Optional[str] = None
):
    """
    Returns:
        (response_text, updated_summary)

    Memory strategy:
    - previous_summary: rolling long-term memory, bounded at 8 sentences
    - history[-6:]: short-term exact message window for immediate context
    - chat response and summary update run concurrently via asyncio.gather
    - config: tracing config for standalone calls; inside the agent graph,
      the graph's config is inherited when this is None
    - user_role: lawyers get a colleague's tone; everyone else plain language
    """

    try:
        history = normalize_history(history or [])

        recent = history[-6:]
        recent_block = ""
        for msg in recent:
            content = msg["content"][:800]
            recent_block += f"{msg['role'].upper()}: {content}\n"

        summary_for_chat = previous_summary or ""

        chat_task = asyncio.create_task(
            chat_chain.ainvoke({
                "audience": audience_guidance(user_role),
                "today": today(),
                "summary": summary_for_chat or "None yet.",
                "recent_block": recent_block or "None yet.",
                "user_input": prompt
            }, config=config)
        )

        summary_task = asyncio.create_task(
            _update_rolling_summary(
                new_message=prompt,
                previous_summary=summary_for_chat,
                config=config
            )
        )

        response_text, updated_summary = await asyncio.gather(
            chat_task, summary_task
        )

        return response_text, updated_summary

    except Exception as e:
        logger.error(f"Chat error: {e}")
        return "Sorry, something went wrong.", previous_summary or ""