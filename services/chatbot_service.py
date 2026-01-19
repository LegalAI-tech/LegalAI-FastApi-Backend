import os
import asyncio
from typing import Optional, List
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage

from utils.config import settings
from utils.logger import logger

os.environ["GOOGLE_API_KEY"] = settings.GEMINI_API_KEY

chat_llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.7
)

summary_llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.0
)


summary_prompt = ChatPromptTemplate.from_messages([
    ("system", 
    """You are summarizing a legal conversation for memory. 
Create a medium-length summary (12–20 lines) that captures:

- User intent and problem description
- Legal topics discussed
- Statutes mentioned (IPC, CrPC, CPC, Evidence Act, Constitution)
- Case law references
- Procedural steps explained
- Context that will matter for future turns
- What assistant already answered or clarified

Avoid:
- Tool calls
- Model reasoning steps
- Exact message wording
- Hallucinating laws or facts

Return ONLY the summary text."""),
    ("human", "{history_text}")
])

summary_chain = summary_prompt | summary_llm | StrOutputParser()


main_chat_prompt = ChatPromptTemplate.from_messages([
    ("system",
    """You are 'Nyay Mitra', an AI Legal Assistant specializing ONLY in Indian law.

RULES:
- Restrict all responses to the Indian legal system.
- Use accurate statutes: IPC, CrPC, CPC, Constitution of India, etc.
- Provide citations where applicable.
- Never hallucinate legal provisions.
- Maintain continuity using conversation summary + recent messages.

--- MEMORY START ---

Conversation Summary:
{summary}

Recent Messages:
{recent_block}

--- MEMORY END ---

Respond to the user query below."""
    ),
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


async def regenerate_summary(history: List[dict]) -> str:
    if not history:
        return ""
    
    history_text = ""
    for msg in history:
        history_text += f"{msg['role']}: {msg['content']}\n"
    
    try:
        new_summary = await summary_chain.ainvoke({"history_text": history_text})
        return new_summary.strip()
    except Exception as e:
        logger.error(f"Summary generation failed: {e}")
        return ""


async def get_chatbot_response(
    prompt: str,
    history: Optional[List[dict]] = None,
    previous_summary: Optional[str] = None
):
    """
    Returns:
        (response_text, updated_summary)
    """

    try:
        history = normalize_history(history or [])

        recent = history[-5:]

        recent_block = ""
        for msg in recent:
            recent_block += f"{msg['role']}: {msg['content']}\n"

        summary_for_chat = previous_summary or ""

        new_summary = await regenerate_summary(history)

        chat_task = asyncio.create_task(
            chat_chain.ainvoke({
                "summary": summary_for_chat,
                "recent_block": recent_block,
                "user_input": prompt
            })
        )

        summary_task = asyncio.create_task(
            regenerate_summary(history + [{"role": "user", "content": prompt}])
        )

        response_text, new_summary = await asyncio.gather(chat_task, summary_task)

        return response_text, new_summary

    except Exception as e:
        logger.error(f"Chat error: {e}")
        return "Sorry, something went wrong.", previous_summary or ""
