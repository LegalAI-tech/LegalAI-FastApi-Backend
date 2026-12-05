import asyncio
from typing import Optional, List, Any, Dict
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form, status
from pydantic import BaseModel, Field
import uuid

from orchestrator.graph import agent_graph
from services.document_ownership import DocumentOwner
from utils.auth import ServiceCaller, require_internal_auth
from utils.logger import logger
from utils.storage import upload_to_hf_hub
from utils.tracing import run_config

router = APIRouter(prefix="/agent")



# Request Schemas
class AgentChatRequest(BaseModel):

    query: str = Field(..., description="User query")
    session_id: Optional[str] = Field(None, description="Session ID for conversation continuity")
    document_id: Optional[str] = Field(None, description="Optional document ID for document-based queries")
    history: Optional[List[dict]] = Field(None, description="Conversation history")
    previous_summary: Optional[str] = Field(None, description="Previous conversation summary")
    conversation_id: Optional[str] = Field(None, description="Conversation identifier")
    conversation_type: Optional[str] = Field(None, description="USER or LAWYER")
    user_role: Optional[str] = Field(None, description="CITIZEN | LAWYER | FIRM_MEMBER")
    matter_id: Optional[str] = Field(None, description="Workspace (matter) ID")
    workspace_memory: Optional[Dict[str, Any]] = Field(None, description="Workspace persistent memory")
    input_language: Optional[str] = Field(None, description="Input language code")
    output_language: Optional[str] = Field(None, description="Desired output language")


class AgentChatResponse(BaseModel):

    response: str = Field(..., description="Agent's response")
    session_id: str = Field(..., description="Session ID")
    updated_summary: Optional[str] = Field(None, description="Updated conversation summary — store and pass back as previous_summary next turn")
    workspace_updates: Optional[Dict[str, Any]] = Field(None, description="Updates to workspace memory")
    agents_used: Optional[List[str]] = Field(None, description="Agents used in processing")
    execution_trace: Optional[List[Any]] = Field(None, description="Agent reasoning trace")
    agent_outputs: Optional[Dict[str, Any]] = Field(None, description="Raw outputs from each agent")
    language_info: Optional[Dict[str, Any]] = Field(None, description="Language processing information")



# Upload Schemas
class UploadAndChatResponse(BaseModel):

    document_id: Optional[str] = Field(None, description="Generated document ID")
    storage_url: str = Field(..., description="Document storage URL")
    response: str = Field(..., description="Agent response")
    session_id: str = Field(   ..., description="Session ID")
    updated_summary: Optional[str] = Field(None, description="Updated conversation summary — store and pass back as previous_summary next turn")
    agents_used: Optional[List[str]] = Field(None, description="Agents used")
    execution_trace: Optional[List[Any]] = Field(None, description="Execution trace")
    agent_outputs: Optional[Dict[str, Any]] = Field(None, description="Agent outputs")
    language_info: Optional[Dict[str, Any]] = Field(None, description="Language processing information")



# Agent Chat Endpoint
def _require_tenant(caller: ServiceCaller) -> str:
    if not caller.tenant_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Document access requires a tenant in the service token."
        )
    return caller.tenant_id


@router.post("/chat", response_model=AgentChatResponse)
async def agent_chat(
    req: AgentChatRequest,
    caller: ServiceCaller = Depends(require_internal_auth)
):
    """
    Agent mode chat.
    Request is routed through the LangGraph orchestrator.
    """

    if req.document_id:
        _require_tenant(caller)

    try:

        session_id = req.session_id or str(uuid.uuid4())

        # Build GraphState
        state = {
            "query": req.query,
            "session_id": session_id,
            "document_id": req.document_id,
            "history": req.history or [],
            "previous_summary": req.previous_summary,
            "conversation_id": req.conversation_id,
            "conversation_type": req.conversation_type,
            # The request may name a more specific role; otherwise use the signed one
            "user_role": req.user_role or caller.user_role,
            "tenant_id": caller.tenant_id,
            "matter_id": req.matter_id,
            "workspace_memory": req.workspace_memory or {},
            "input_language": req.input_language,
            "output_language": req.output_language
        }

        logger.info(
            f"Agent chat request received "
            f"(session={session_id}) "
            f"query='{req.query[:50]}...'"
        )


        config = run_config(
            run_name="agent_chat",
            tenant_id=caller.tenant_id,
            session_id=session_id,
            tags=[t for t in (req.conversation_type, req.user_role) if t],
        )

        result = await asyncio.wait_for(agent_graph.ainvoke(state, config=config), timeout=100)

        return AgentChatResponse(
            response=result.get("final_response") or "No response generated.",
            session_id=session_id,
            updated_summary=result.get("updated_summary"),
            workspace_updates=result.get("workspace_updates"),
            agents_used=result.get("agents_used") or [],
            execution_trace=result.get("execution_trace") or [],
            agent_outputs=result.get("agent_outputs") or {},
            language_info={
                "detected_language": result.get("detected_language"),
                "translated_query": result.get("translated_query"),
                "translated_response": result.get("translated_response")
            }
        )

    except asyncio.TimeoutError:
 
        logger.error("Agent chat timed out")
 
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="The agent took too long to respond. Please try again."
        )
 
    except Exception as e:
 
        logger.error(f"Agent chat error: {e}", exc_info=True)
 
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The agent encountered an internal error."
        )



# Upload and Chat Endpoint
@router.post("/upload-and-chat", response_model=UploadAndChatResponse)
async def upload_and_chat(
    file: UploadFile = File(...),
    query: str = Form(...),
    session_id: Optional[str] = Form(None),
    previous_summary: Optional[str] = Form(None),
    input_language: Optional[str] = Form(None),
    output_language: Optional[str] = Form(None),
    user_role: Optional[str] = Form(None),
    caller: ServiceCaller = Depends(require_internal_auth)
):

    tenant_id = _require_tenant(caller)
    user_role = user_role or caller.user_role

    try:

        session_id = session_id or str(uuid.uuid4())

        # Step 1 — Upload file and its ownership manifest to storage
        storage_url = await upload_to_hf_hub(
            file,
            DocumentOwner(tenant_id=tenant_id, matter_id=caller.matter_id), caller.upload_id
        )

        if not storage_url:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Document storage is unavailable. Please try again."
            )

        logger.info(
            f"File uploaded successfully: {file.filename}"
        )

        # Step 2 — Build GraphState
        state = {
            "query":            query,
            "session_id":       session_id,
            "storage_url":      storage_url,
            "filename":         file.filename,
            "previous_summary": previous_summary,
            "input_language":   input_language,
            "output_language":  output_language,
            "user_role":        user_role,
            "tenant_id":        tenant_id,
            "owner_matter_id":  caller.matter_id
        }

        # Step 3 — Invoke orchestrator
        config = run_config(
            run_name="agent_upload_and_chat",
            tenant_id=tenant_id,
            session_id=session_id,
            tags=[t for t in ("upload", user_role) if t],
        )

        result = await asyncio.wait_for(
            agent_graph.ainvoke(state, config=config),
            timeout=150
        )


        # Step 4 — Build response
        return UploadAndChatResponse(
            document_id=result.get("ingested_document_id"),
            storage_url=storage_url,
            response=result.get("final_response") or "No response generated.",
            session_id=session_id,
            updated_summary=result.get("updated_summary"),
            agents_used=result.get("agents_used") or [],
            execution_trace=result.get("execution_trace") or [],
            agent_outputs=result.get("agent_outputs") or {},
            language_info={
                "detected_language":   result.get("detected_language"),
                "translated_query":    result.get("translated_query"),
                "translated_response": result.get("translated_response")
            }
        )

    except HTTPException:
        raise

    except asyncio.TimeoutError:

        logger.error("Upload and chat timed out")

        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="The request took too long to process. Please try again."
        )

    except Exception as e:

        logger.error(f"Upload and chat error: {e}", exc_info=True)

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Upload and chat failed."
        )
