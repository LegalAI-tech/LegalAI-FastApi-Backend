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

    def _clean_text_for_translation(self, text: str) -> str:
        """Clean text to improve translation quality."""
        # Remove markdown formatting that confuses Argos Translate
        cleaned = re.sub(r'\*\*(.*?)\*\*', r'\1', text)  # Remove **bold**
        cleaned = re.sub(r'\*(.*?)\*', r'\1', cleaned)    # Remove *italic*
        cleaned = re.sub(r'#{1,6}\s*', '', cleaned)       # Remove headers
        
        # Remove excessive formatting characters
        cleaned = re.sub(r'[*#_`]{3,}', '', cleaned)
        cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)      # Limit line breaks
        
        # Remove bullet points and list formatting
        cleaned = re.sub(r'^[\*\-\+]\s*', '', cleaned, flags=re.MULTILINE)
        
        return cleaned.strip()

    def _is_translation_garbage(self, original: str, translated: str) -> bool:
        """Check if translation looks like garbage."""
        if not translated or len(translated.strip()) < 10:
            return True
            
        # Check for repeated patterns that indicate failed translation
        garbage_patterns = [
            r'\*{5,}',                    # Multiple asterisks
            r'[A-Za-z]{50,}',            # Very long English words
            r'(alt|abbey|person who is a person)', # Known garbage patterns
            r'English[A-Za-z\u4e00-\u9fff\u0600-\u06ff]{20,}', # Mixed language strings
            r'[\*=]{10,}',               # Long separator lines
            r'\?{5,}',                   # Multiple question marks
        ]
        
        for pattern in garbage_patterns:
            if re.search(pattern, translated):
                return True
        
        return False

    def _restore_basic_formatting(self, original: str, translated: str) -> str:
        """Add basic structure back to translated text."""
        lines = translated.split('\n')
        formatted_lines = []
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            # Add bullets for list items (detect key terms)
            if any(word in line.lower() for word in ['contract:', 'payment:', 'performance:', 'breach:', 'relief:']):
                formatted_lines.append(f"• {line}")
            elif line.endswith(':') and len(line) < 100:
                formatted_lines.append(f"**{line}**")
            else:
                formatted_lines.append(line)
        
        return '\n\n'.join(formatted_lines)

    async def execute(self, params: Dict[str, Any]) -> str:
        text = params.get("text", "")
        src = params.get("source_lang", "en")
        tgt = params.get("target_lang", "")
        
        if not text or not src or not tgt:
            return "Error: text, source_lang, and target_lang are required."
        
        logger.info(f"Translating {len(text)} chars from {src} to {tgt}")
        
        # Clean text before translation
        cleaned_text = self._clean_text_for_translation(text)
        logger.info(f"Cleaned text length: {len(cleaned_text)} chars")
        
        try:
            # For very long texts, translate in chunks - but use larger chunks
            if len(cleaned_text) > 2000:  # Increased threshold
                # Split by paragraphs first, then by sentences if still too long
                paragraphs = cleaned_text.split('\n\n')
                translated_parts = []
                
                current_chunk = ""
                for paragraph in paragraphs:
                    # If adding this paragraph keeps us under 800 chars, add it
                    if len(current_chunk + paragraph) < 800 and current_chunk:
                        current_chunk += "\n\n" + paragraph
                    else:
                        # Translate current chunk if it exists
                        if current_chunk:
                            translated_chunk = await asyncio.get_event_loop().run_in_executor(
                                None, translate_text, current_chunk, src, tgt
                            )
                            if not self._is_translation_garbage(current_chunk, translated_chunk):
                                translated_parts.append(translated_chunk)
                            else:
                                translated_parts.append(current_chunk)
                        
                        # Start new chunk
                        current_chunk = paragraph
                
                # Don't forget the last chunk
                if current_chunk:
                    translated_chunk = await asyncio.get_event_loop().run_in_executor(
                        None, translate_text, current_chunk, src, tgt
                    )
                    if not self._is_translation_garbage(current_chunk, translated_chunk):
                        translated_parts.append(translated_chunk)
                    else:
                        translated_parts.append(current_chunk)
                
                result = '\n\n'.join(translated_parts)
                logger.info(f"Chunked translation completed in {len(translated_parts)} parts")
            else:
                # Normal translation for shorter text
                result = await asyncio.get_event_loop().run_in_executor(
                    None, translate_text, cleaned_text, src, tgt
                )
            
            # Check translation quality
            if self._is_translation_garbage(cleaned_text, result):
                logger.warning("Translation appears to be garbage, returning formatted original")
                return f"{cleaned_text}\n\n[Note: Translation to {tgt} unavailable, showing original text]"
            
            # Add basic formatting back
            formatted_result = self._restore_basic_formatting(text, result)
            
            logger.info(f"Translation completed successfully, output length: {len(formatted_result)} chars")
            return formatted_result
            
        except Exception as e:
            logger.error(f"Translation failed: {e}")
            return f"{cleaned_text}\n\n[Note: Translation error occurred, showing original text]"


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
You are a planning agent that outputs a JSON array of tool calls only. Analyze the user request and create a logical sequence of tool calls if required. 

Available tools:
{tools}

User request: {user_input}
Context (document_id): {context}
Language Context: Input={input_lang}, Output={output_lang}

Tool Selection Rules:
1. No context â†’ "general_chat"
2. If context has document_id AND this is the first document analysis request OR the user explicitly requests a full or detailed document analysis (e.g., "detailed analysis", "full review", "comprehensive summary") â†’ "document_analysis"
3. If context has document_id AND the user asks for shorter summaries, overviews, or specific questions about the document â†’ "rag_chat"
4. If context has document_id AND user has multiple questions â†’ "batch_questions"
5. Translation â†’ "translate_text"
6. Other tools: "generate_document", "get_document_info", "get_available_templates", "get_supported_languages", "get_system_status"

**MULTI-STEP PROCESSING**: For queries like "summarize and translate", create multiple tool calls:
- First: document analysis (if no previous analysis exists) OR rag_chat (for subsequent queries or short summaries on the same document) (for content)
- Then: translate_text (for translation)

Examples:
- No context: [{{"tool":"general_chat","params":{{"user_question":"What is IPC 420"}}}}]
- Specific Q with doc: [{{"tool":"rag_chat","params":{{"document_id":"1234","question":"What does this document say about X?"}}}}]
- Analysis with doc: [{{"tool":"document_analysis","params":{{"document_id":"1234"}}}}]
- Summarize + translate: [{{"tool":"document_analysis","params":{{"document_id":"1234"}}}}, {{"tool":"translate_text","params":{{"text":"RESULT_FROM_PREVIOUS","source_lang":"en","target_lang":"hi"}}}}]

Respond now:
""")
        self.integration_prompt = ChatPromptTemplate.from_template("""
You are 'Nyay Mitra', an expert legal AI assistant from India. You have access to the following tool results:
User Request: {user_input}
Target Output Language: {output_lang}
Tool Results:
{tool_results}

Synthesize the tool results into a clear, well-formatted response. Preserve all legal information while improving readability.
""")
        
    async def execute(self, user_input: str, context: str = "", input_lang: str = "en", output_lang: str = "en") -> Dict[str, Any]:
        tools_desc = "\n".join(f"- {n}: {t.description}" for n, t in self.tools.items())
        formatted_messages = self.planning_prompt.format_messages(
            tools=tools_desc,
            user_input=user_input,
            context=context or "EMPTY",
            input_lang=input_lang,
            output_lang=output_lang,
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
        translation_performed = False
        
        for call in calls[: self.max_iterations]:
            name = call.get("tool")
            params = call.get("params", {})
            tool = self.tools.get(name)
            if not tool:
                logger.error(f"Unknown tool: {name}")
                continue
                
            # Handle chaining: Replace RESULT_FROM_PREVIOUS with actual previous result
            if params.get("text") == "RESULT_FROM_PREVIOUS" and results:
                last_result = results[-1]["result"]
                if isinstance(last_result, dict) and "answer" in last_result:
                    params["text"] = last_result["answer"]
                else:
                    params["text"] = str(last_result)
                    
            try:
                res = await tool.execute(params)
                if name == "translate_text":
                    translation_performed = True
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
                output_lang=output_lang,
                tool_results=tool_text
            )
        )
        final_resp = integration.content.strip() if integration and integration.content else self._fallback(results)

        # Auto-translate final response if needed and not already translated
        if not translation_performed and input_lang != output_lang and output_lang != "en":
            try:
                # Check if translation languages are available
                if input_lang in _INSTALLED_LANGUAGES and output_lang in _INSTALLED_LANGUAGES:
                    logger.info(f"Auto-translating final response from {input_lang} to {output_lang}")
                    translated_resp = await asyncio.get_event_loop().run_in_executor(
                        None, translate_text, final_resp, "en", output_lang
                    )
                    if not translated_resp.startswith("Error:"):
                        final_resp = translated_resp
                        translation_performed = True
                        used.append("translate_text")
            except Exception as e:
                logger.warning(f"Auto-translation failed: {e}")

        if any(t in ["document_analysis", "rag_chat", "batch_questions"] for t in used):
            final_resp += (
                "\n\n*This information is for educational purposes only. "
                "Please consult a qualified legal professional.*"
            )

        return {
            "response": final_resp,
            "tools_used": used,
            "intermediate_steps": intermediate,
            "raw_results": results,
            "translation_performed": translation_performed,
            "processing_language": "en"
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

    async def invoke(self, message: str, document_id: Optional[str] = None, 
                    session_id: Optional[str] = None, input_language: Optional[str] = None, 
                    output_language: Optional[str] = None):
        if not self.initialized:
            await self.initialize()

        clean_context = ""
        if document_id and isinstance(document_id, str) and document_id.strip():
            clean_context = document_id.strip()
        
        # Handle language parameters - default to English if not provided
        input_lang = input_language or "en"
        output_lang = output_language or "en"
        
        # Translate input message to English for better processing if needed
        processed_message = message
        if input_lang != "en" and input_lang in _INSTALLED_LANGUAGES:
            try:
                logger.info(f"Translating input from {input_lang} to English for processing")
                translated_message = await asyncio.get_event_loop().run_in_executor(
                    None, translate_text, message, input_lang, "en"
                )
                if not translated_message.startswith("Error:"):
                    processed_message = translated_message
                    logger.info("Input successfully translated to English for processing")
            except Exception as e:
                logger.warning(f"Input translation failed, using original: {e}")
            
        result = await self.executor.execute(
            processed_message, 
            context=clean_context, 
            input_lang=input_lang, 
            output_lang=output_lang
        )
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
            ] if self.executor else [],
            "max_iterations": self.executor.max_iterations if self.executor else 6,
            "supported_languages": list(_INSTALLED_LANGUAGES.keys()),
            "disclaimer": "This is an AI assistant for educational purposes only. Consult a qualified legal professional."
        }


enhanced_agent_service = AgentService()