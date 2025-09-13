import asyncio
import json
import uuid
from typing import Any, Dict, List, Optional
from pathlib import Path
import re

from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from services.chatbot_service import get_chatbot_response
from services.rag_service import rag_service
from services.translate_service import translate_text, _INSTALLED_LANGUAGES
from services.docgen_service import generate_document
from utils.logger import logger
from utils.config import settings


class AsyncAgentTool:
    def __init__(self, name: str, description: str, parameter_schema: str = "{}"):
        self.name = name
        self.description = description
        self.parameter_schema = parameter_schema

    async def execute(self, params: Dict[str, Any]) -> Any:
        raise NotImplementedError


class GeneralChatTool(AsyncAgentTool):
    def __init__(self):
        super().__init__(
            "general_chat",
            "Answer general questions as a Legal AI assistant.",
            '{"user_question": "str"}'
        )

    async def execute(self, params: Dict[str, Any]) -> str:
        prompt = params.get("user_question", "").strip()
        if not prompt:
            return "Error: Please provide a question."
        return await get_chatbot_response(prompt)


class DocumentAnalysisTool(AsyncAgentTool):
    def __init__(self):
        super().__init__(
            "document_analysis",
            "Get analysis for a document.",
            '{"document_id": "str"}'
        )

    async def execute(self, params: Dict[str, Any]) -> str:
        doc_id = params.get("document_id", "").strip() if params.get("document_id") else ""
        if not doc_id:
            return "Error: Document ID is required for document analysis."
        return await rag_service.get_suggestions_for_document(doc_id)


class RagChatTool(AsyncAgentTool):
    def __init__(self):
        super().__init__(
            "rag_chat",
            "Answer questions about a document.",
            '{"document_id": "str", "question": "str"}'
        )

    async def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        doc_id = params.get("document_id")
        question = params.get("question", "").strip() if params.get("question") else ""
        
        # Handle None or empty document_id
        if not doc_id or (isinstance(doc_id, str) and not doc_id.strip()):
            return {
                "answer": "Error: Document ID is required to answer questions about a document.",
                "sources": "",
                "status": "error"
            }
        
        doc_id = doc_id.strip() if isinstance(doc_id, str) else str(doc_id)
        
        if not question:
            return {
                "answer": "Error: Question is required.",
                "sources": "",
                "status": "error"
            }
        return await rag_service.answer_query(question, doc_id)


class BatchQuestionsTool(AsyncAgentTool):
    def __init__(self):
        super().__init__(
            "batch_questions",
            "Answer multiple questions about a document.",
            '{"document_id": "str", "questions": ["str", ...]}'
        )

    async def execute(self, params: Dict[str, Any]) -> List[Dict[str, Any]]:
        doc_id = params.get("document_id")
        questions = params.get("questions", [])
        
        # Handle None or empty document_id
        if not doc_id or (isinstance(doc_id, str) and not doc_id.strip()):
            return [{
                "question": "",
                "answer": "Error: Document ID is required to answer questions about a document.",
                "status": "error",
                "sources": ""
            }]
        
        doc_id = doc_id.strip() if isinstance(doc_id, str) else str(doc_id)
        
        if not isinstance(questions, list) or not questions:
            return [{
                "question": "",
                "answer": "Error: Questions are required.",
                "status": "error",
                "sources": ""
            }]
            
        results: List[Dict[str, Any]] = []
        for q in questions:
            res = await rag_service.answer_query(q, doc_id)
            if isinstance(res, dict):
                results.append({
                    "question": q,
                    "answer": res.get("answer", ""),
                    "status": res.get("status", ""),
                    "sources": res.get("sources", "")
                })
            else:
                results.append({
                    "question": q,
                    "answer": str(res),
                    "status": "success",
                    "sources": ""
                })
        return results


class TranslateTool(AsyncAgentTool):
    def __init__(self):
        super().__init__(
            "translate_text",
            "Translate text between languages.",
            '{"text": "str", "source_lang": "str", "target_lang": "str"}'
        )

    async def execute(self, params: Dict[str, Any]) -> str:
        text = params.get("text", "")
        src = params.get("source_lang", "")
        tgt = params.get("target_lang", "")
        if not text or not src or not tgt:
            return "Error: text, source_lang, and target_lang are required."
        return await asyncio.get_event_loop().run_in_executor(
            None, translate_text, text, src, tgt
        )


class GenerateDocumentTool(AsyncAgentTool):
    def __init__(self):
        super().__init__(
            "generate_document",
            "Generate a document from a template.",
            '{"template_name": "str", "template_data": "dict"}'
        )

    async def execute(self, params: Dict[str, Any]) -> str:
        tpl = params.get("template_name", "").strip()
        data = params.get("template_data", {})
        if not tpl:
            return "Error: template_name is required."
        return await generate_document(tpl, data)


class DocumentInfoTool(AsyncAgentTool):
    def __init__(self):
        super().__init__(
            "get_document_info",
            "Get document metadata.",
            '{"document_id": "str"}'
        )

    async def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        doc_id = params.get("document_id", "").strip() if params.get("document_id") else ""
        return {
            "document_id": doc_id,
            "chunk_count": rag_service._get_document_chunk_count(doc_id),
            **rag_service.get_indexing_status()
        }


class GetTemplatesTool(AsyncAgentTool):
    def __init__(self):
        super().__init__(
            "get_available_templates",
            "List template files.",
            "{}"
        )

    async def execute(self, params: Dict[str, Any]) -> List[str]:
        tpl_dir = Path(__file__).parent.parent / "templates"
        if not tpl_dir.exists():
            return []
        return [f.name for f in tpl_dir.glob("*.j2")]


class GetLanguagesTool(AsyncAgentTool):
    def __init__(self):
        super().__init__(
            "get_supported_languages",
            "List supported translation languages.",
            "{}"
        )

    async def execute(self, params: Dict[str, Any]) -> List[str]:
        return list(_INSTALLED_LANGUAGES.keys())


class GetStatusTool(AsyncAgentTool):
    def __init__(self):
        super().__init__(
            "get_system_status",
            "Get system status.",
            "{}"
        )

    async def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "rag_service": rag_service.get_indexing_status(),
            "translation_service": list(_INSTALLED_LANGUAGES.keys()),
            "agent_service": True
        }


class CustomAsyncAgentExecutor:
    def __init__(self, llm: ChatGoogleGenerativeAI, tools: List[AsyncAgentTool]):
        self.llm = llm
        self.tools = {t.name: t for t in tools}
        self.max_iterations = 6
        self.planning_prompt = ChatPromptTemplate.from_template("""
You are a planning agent. You MUST respond with a valid JSON list only.

Available tools:
{tools}

User request: {user_input}
Context (document_id): {context}

CRITICAL RULES FOR TOOL SELECTION:
1. If context is EMPTY or NULL: ALWAYS use "general_chat"
2. If context has document_id AND user wants analysis/summary/overview: use "document_analysis" 
3. If context has document_id AND user asks specific questions: use "rag_chat"
4. If context has document_id AND user has multiple questions: use "batch_questions"
5. For translation: use "translate_text"
6. For document generation: use "generate_document"
7. For document metadata/info: use "get_document_info"
8. For listing templates: use "get_available_templates"
9. For supported languages: use "get_supported_languages"
10. For system status: use "get_system_status"

NEVER use rag_chat, document_analysis, or batch_questions without a valid document_id in context.

Examples:
Context empty: [{{"tool":"general_chat","params":{{"user_question":"What is IPC 420"}}}}]
Context with doc: [{{"tool":"rag_chat","params":{{"document_id":"1234","question":"What does this document say about X?"}}}}]
Analysis request: [{{"tool":"document_analysis","params":{{"document_id":"1234"}}}}]
Document info: [{{"tool":"get_document_info","params":{{"document_id":"1234"}}}}]
List templates: [{{"tool":"get_available_templates","params":{{}}}}]
Supported languages: [{{"tool":"get_supported_languages","params":{{}}}}]
System status: [{{"tool":"get_system_status","params":{{}}}}]

Respond now:
""")
        self.integration_prompt = ChatPromptTemplate.from_template("""
You are 'Nyay Mitra', an expert legal AI assistant from India. You have access to the following tool results:
User Request: {user_input}
Tool Results:
{tool_results}
Synthesize the tool results into a clear, well-formatted response. Preserve all legal information while improving readability.
""")

    async def execute(self, user_input: str, context: str = "") -> Dict[str, Any]:
        tools_desc = "\n".join(f"- {n}: {t.description}" for n, t in self.tools.items())
        formatted_messages = self.planning_prompt.format_messages(
            tools=tools_desc,
            user_input=user_input,
            context=context or "EMPTY",
            max_iter=self.max_iterations,
        )
        logger.info(f"Sending planning prompt: {formatted_messages}")

        plan = await self.llm.ainvoke(formatted_messages)
        raw_content = plan.content.strip()
        logger.info(f"Received planning response: {raw_content!r}")

        json_text = raw_content
        match = re.search(r"```json\s*(.*?)\s*```", raw_content, re.DOTALL | re.IGNORECASE)
        if match:
            json_text = match.group(1)
            logger.info("Extracted JSON from markdown fences in planner output.")

        try:
            calls = json.loads(json_text)
            if not isinstance(calls, list):
                raise ValueError("Planning output JSON is not a list")
        except Exception as e:
            logger.warning(f"Plan parse failed: {e}. Falling back to general_chat")
            calls = [{"tool": "general_chat", "params": {"user_question": user_input}}]

        results, used, intermediate = [], [], []
        for call in calls[: self.max_iterations]:
            name = call.get("tool")
            params = call.get("params", {})
            tool = self.tools.get(name)
            if not tool:
                logger.error(f"Unknown tool: {name}")
                continue
            try:
                res = await tool.execute(params)
            except Exception as e:
                logger.error(f"Tool {name} failed: {e}")
                res = f"Error executing {name}: {e}"
            results.append({"tool": name, "result": res})
            used.append(name)
            intermediate.append({"tool": name, "params": params, "result": res})

        tool_text = "\n---\n".join(f"{r['tool']}: {r['result']}" for r in results)
        integration = await self.llm.ainvoke(
            self.integration_prompt.format_messages(
                user_input=user_input,
                tool_results=tool_text
            )
        )
        final_resp = integration.content.strip() if integration and integration.content else self._fallback(results)

        if any(t in ["document_analysis", "rag_chat", "batch_questions"] for t in used):
            final_resp += (
                "\n\n*This information is for educational purposes only. "
                "Please consult a qualified legal professional.*"
            )

        return {
            "response": final_resp,
            "tools_used": used,
            "intermediate_steps": intermediate,
            "raw_results": results
        }

    def _fallback(self, results: List[Dict[str, Any]]) -> str:
        if not results:
            return "No results available."
        return "\n".join(f"{r['tool']}: {r['result']}" for r in results)


class AgentService:
    def __init__(self):
        self.llm: Optional[ChatGoogleGenerativeAI] = None
        self.executor: Optional[CustomAsyncAgentExecutor] = None
        self.initialized = False

    async def initialize(self):
        if self.initialized:
            return
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            temperature=0.2,
            max_tokens=4096,
            google_api_key=settings.GEMINI_API_KEY
        )
        tools = [
            GeneralChatTool(),
            DocumentAnalysisTool(),
            RagChatTool(),
            BatchQuestionsTool(),
            TranslateTool(),
            GenerateDocumentTool(),
            DocumentInfoTool(),
            GetTemplatesTool(),
            GetLanguagesTool(),
            GetStatusTool()
        ]
        self.executor = CustomAsyncAgentExecutor(self.llm, tools)
        self.initialized = True

    async def invoke(self, message: str, document_id: Optional[str] = None, session_id: Optional[str] = None):
        if not self.initialized:
            await self.initialize()

        clean_context = ""
        if document_id and isinstance(document_id, str) and document_id.strip():
            clean_context = document_id.strip()
            
        result = await self.executor.execute(message, context=clean_context)
        result["session_id"] = session_id or result.get("session_id") or str(uuid.uuid4())
        return result

    def get_capabilities(self) -> Dict[str, Any]:
        return {
            "name": "Nyay Mitra",
            "version": "2.0.0",
            "model": "gemini-2.0-flash",
            "tools": [
                {"name": t.name, "description": t.description, "params": t.parameter_schema}
                for t in self.executor.tools.values()
            ],
            "max_iterations": self.executor.max_iterations,
            "supported_languages": list(_INSTALLED_LANGUAGES.keys()),
            "disclaimer": "This is an AI assistant for educational purposes only. Consult a qualified legal professional."
        }


enhanced_agent_service = AgentService()