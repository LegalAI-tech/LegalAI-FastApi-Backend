import os
import asyncio
from typing import Optional, List
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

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


# Rolling summary prompt — updates existing summary with only the new message
# instead of regenerating from full history each turn.
# Keeps input tokens bounded regardless of conversation length.
summary_prompt = ChatPromptTemplate.from_messages([
    ("system",
     """You maintain a rolling memory summary of a legal conversation.
You will receive the existing summary and the latest user message.
Update the summary to include the new information.

Rules:
- Keep the total summary under 10 sentences
- Preserve all important legal context from the existing summary
- Capture the user's intent, statutes discussed, and what was resolved
- Drop older less-relevant details if needed to stay within 10 sentences
- Return ONLY the updated summary text, no preamble"""),
    ("human",
     """Existing Summary:
{previous_summary}

Latest User Message:
{new_message}

Updated Summary:""")
])

summary_chain = summary_prompt | summary_llm | StrOutputParser()


main_chat_prompt = ChatPromptTemplate.from_messages([
    ("system",
     """You are 'Nyay Mitra', an AI Legal Assistant specializing ONLY in Indian law.

STRICT RULES:
- Answer ONLY questions related to the Indian legal system
- Use accurate statutes: IPC, CrPC, CPC, Constitution of India, specific Acts, etc.
- Provide section citations where applicable
- Never hallucinate legal provisions or case names
- If a question is outside Indian law, politely decline and redirect
- Maintain full continuity using the conversation summary and recent messages below

--- CONVERSATION MEMORY ---

Summary of prior conversation:
{summary}

Recent messages:
{recent_block}

--- END MEMORY ---

Now respond to the user's latest message."""),
    ("human", "{user_input}")
])

chat_chain = main_chat_prompt | chat_llm | StrOutputParser()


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
    previous_summary: str
) -> str:
    try:
        updated = await summary_chain.ainvoke({
            "previous_summary": previous_summary or "No prior conversation.",
            "new_message": new_message
        })
        return updated.strip()
    except Exception as e:
        logger.error(f"Summary update failed: {e}")
        return previous_summary or ""


async def get_chatbot_response(
    prompt: str,
    history: Optional[List[dict]] = None,
    previous_summary: Optional[str] = None
):
    """
    Returns:
        (response_text, updated_summary)

    Memory strategy:
    - previous_summary: rolling long-term memory, bounded at 8 sentences
    - history[-6:]: short-term exact message window for immediate context
    - chat response and summary update run concurrently via asyncio.gather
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
                "summary": summary_for_chat,
                "recent_block": recent_block,
                "user_input": prompt
            })
        )

        summary_task = asyncio.create_task(
            _update_rolling_summary(
                new_message=prompt,
                previous_summary=summary_for_chat
            )
        )

        response_text, updated_summary = await asyncio.gather(
            chat_task, summary_task
        )

        return response_text, updated_summary

    except Exception as e:
        logger.error(f"Chat error: {e}")
        return "Sorry, something went wrong.", previous_summary or ""