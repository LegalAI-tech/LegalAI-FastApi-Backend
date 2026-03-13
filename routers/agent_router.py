# from typing import Optional, List, Any, Dict
# from fastapi import APIRouter, HTTPException, UploadFile, File, Form, status
# from pydantic import BaseModel, Field
# import uuid

# from orchestrator.graph import agent_graph
# from utils.logger import logger
# from utils.storage import upload_to_hf_hub

# router = APIRouter(prefix="/api/agent")

# class AgentChatRequest(BaseModel):

#     query: str = Field(..., description="User query")
#     document_id: Optional[str] = Field(None, description="Optional document ID for document-based queries")
#     session_id: Optional[str] = Field(None, description="Session ID for conversation continuity")
#     input_language: Optional[str] = Field(None, description="Input language code (auto-detected if not provided)")
#     output_language: Optional[str] = Field(None, description="Output language code")

# class AgentChatResponse(BaseModel):
#     response: str = Field(..., description="Agent's response")
#     session_id: str = Field(..., description="Session ID")
#     agents_used: Optional[List[str]] = Field(None, description="List of agents used in processing the query")
#     execution_trace: Optional[List[Any]] = Field(None, description="Execution trace of the agent's reasoning steps")
#     agents_outputs: Optional[Dict[str, Any]] = Field(None, description="Raw agent results")
#     language_info: Optional[Dict[str, Any]] = Field(None, description="Language detection and processing info")

# class UploadAndChatRequest(BaseModel):
#     file: UploadFile = Field(..., description="File to be uploaded and analyzed")
#     query: str = Field(..., description="User query related to the uploaded document")
#     session_id: Optional[str] = Field(None, description="Session ID for conversation continuity")

# class UploadAndChatResponse(BaseModel):
#     document_id: str = Field(..., description="Generated document ID")
#     storage_url: str = Field(..., description="Document storage URL")
#     agent_response: Any = Field(..., description="Agent's analysis response")
#     session_id: str = Field(..., description="Session ID")
#     agents_used: Optional[List[str]] = Field(None, description="List of agents used")
#     execution_trace: Optional[List[Any]] = Field(None, description="Execution trace of the agent's reasoning steps")
#     agents_outputs: Optional[Dict[str, Any]] = Field(None, description="Raw agent results")
#     language_info: Optional[Dict[str, Any]] = Field(None, description="Language processing information")
    

# @router.post("/chat", response_model=AgentChatResponse)
# async def agent_chat(req: AgentChatRequest):
#     """
#     Agent mode chat.
#     Request is routed through the LangGraph orchestrator.
#     """

#     try:

#         session_id = req.session_id or str(uuid.uuid4())

#         # Build GraphState
#         state = {
#             "query": req.query,
#             "session_id": session_id,
#             "document_id": req.document_id,
#             "input_language": req.input_language,
#             "output_language": req.output_language
#         }

#         logger.info(
#             f"Agent chat request received (session={session_id}) "
#             f"query='{req.query[:50]}...'"
#         )

#         # Invoke orchestrator
#         result = await agent_graph.ainvoke(state)

#         return AgentChatResponse(
#             response=result["response"],
#             session_id=session_id,
#             agents_used=result.get("agents_used"),
#             execution_trace=result.get("execution_trace"),
#             agents_outputs=result.get("agents_outputs"),
#             language_info=result.get("language_info")
#         )

#     except Exception as e:

#         logger.error(f"Agent chat error: {e}", exc_info=True)

#         raise HTTPException(
#             status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
#             detail="The agent encountered an internal error."
#         )
    

# @router.post("/upload-and-chat")
# async def upload_and_chat(req: UploadAndChatRequest):

#     try:

#         session_id = req.session_id or str(uuid.uuid4())

#         # Step 1: Upload file
#         storage_url = await upload_to_hf_hub(req.file)

#         # Step 2: Send request to orchestrator
#         state = {
#             "query": req.query,
#             "session_id": session_id,
#             "storage_url": storage_url,
#             "filename": req.file.filename
#         }

#         # Step 3 — Run orchestrator
#         result = await agent_graph.ainvoke(state)

#         # Step 4 — Construct response
#         return UploadAndChatResponse(
#             document_id=result["document_id"],
#             storage_url=storage_url,
#             response=result["response"],
#             session_id=session_id,
#             agents_used=result.get("agents_used"),
#             execution_trace=result.get("execution_trace"),
#             language_info=result.get("language_info")
#         )

#     except Exception as e:

#         logger.error(f"Upload and chat error: {e}", exc_info=True)

#         raise HTTPException(
#             status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
#             detail="Upload and chat failed."
#         )