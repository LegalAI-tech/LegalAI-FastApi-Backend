from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field
from typing import List, Optional

from agents.general_chat_agent import GeneralChatAgent
from utils.logger import logger
from utils.tracing import run_config

router = APIRouter()


class ChatRequest(BaseModel):
    prompt: str = Field(
        ..., min_length=1, max_length=2000,
        description="The user's legal query (Indian law only)."
    )
    history: Optional[List[dict]] = Field(
        default=None,
        description="Conversation history for context continuity."
    )
    summary: Optional[str] = Field(
        default=None,
        description="Summary of previous interactions."
    )


class ChatResponse(BaseModel):
    response: str = Field(
        ...,
        description="The chatbot's generated response."
    )
    updated_summary: Optional[str] = Field(
        None,
        description="Updated conversation summary."
    )


general_chat_agent = GeneralChatAgent()


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="General legal chat (Indian law)",
    description="Handles general Indian legal queries without document context."
)
async def handle_general_chat(request: ChatRequest):
    """
    Thin router:
    - validates request
    - delegates to GeneralChatAgent
    """

    logger.info(f"General chat request received: '{request.prompt[:50]}...'")

    try:
        result = await general_chat_agent.run({
            "query": request.prompt,
            "history": request.history,
            "previous_summary": request.summary,
            "config": run_config(run_name="legacy_chat", tags=["legacy_chat"])
        })

        return ChatResponse(
            response=result["response"],
            updated_summary=result.get("updated_summary")
        )

    except Exception as e:
        logger.error(f"Error in general chat route: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred while processing your request."
        )
