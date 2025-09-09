"""
Enhanced Agent Service with Custom Async Implementation (Option 3).
Replaces LangChain's synchronous tool constraints with proper async handling.
"""

import asyncio
import json
import re
from typing import Dict, List, Any, Optional, Union
from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

# Import existing services directly
from services.chatbot_service import get_chatbot_response
from services.rag_service import rag_service
from services.translate_service import translate_text, _INSTALLED_LANGUAGES
from services.docgen_service import generate_document
from utils.logger import logger
from utils.config import settings


class AsyncAgentTool:
    """Base class for async agent tools."""
    def __init__(self, name: str, description: str, parameter_schema: str = ""):
        self.name = name
        self.description = description
        self.parameter_schema = parameter_schema

    async def execute(self, input_params: str) -> str:
        """Execute the tool with given parameters."""
        raise NotImplementedError


class GeneralChatTool(AsyncAgentTool):
    def __init__(self):
        super().__init__(
            "general_chat",
            "Answer general questions not related to specific documents. Use when user asks general legal questions, definitions, or explanations not requiring document context.",
            "Input: user_question"
        )

    async def execute(self, prompt: str) -> str:
        try:
            if not prompt.strip():
                return "Error: Please provide a question."
            
            result = await get_chatbot_response(prompt.strip())
            return result
        except Exception as e:
            logger.error(f"Error in general chat tool: {e}")
            return f"I encountered an error processing your question: {str(e)}"


class DocumentAnalysisTool(AsyncAgentTool):
    def __init__(self):
        super().__init__(
            "document_analysis",
            "Get comprehensive analysis and suggestions for a legal document. Use when user asks for document analysis, summary, suggestions, or wants to understand what a document contains.",
            "Input: document_id"
        )

    async def execute(self, document_id: str) -> str:
        try:
            if not document_id.strip():
                return "Error: Document ID is required for analysis."
            
            result = await rag_service.get_suggestions_for_document(document_id.strip())
            return result
        except Exception as e:
            logger.error(f"Error in document analysis tool: {e}")
            return f"Error analyzing document: {str(e)}"


class RagChatTool(AsyncAgentTool):
    def __init__(self):
        super().__init__(
            "rag_chat",
            "Answer specific questions about a document using RAG. Use when user asks specific questions about document content or needs detailed answers from the document.",
            "Input: document_id|question"
        )

    async def execute(self, query_params: str) -> str:
        try:
            if "|" not in query_params:
                return "Error: Please provide document_id and question separated by |"
            
            parts = query_params.split("|", 1)
            if len(parts) != 2:
                return "Error: Please provide document_id and question separated by |"
            
            document_id, question = [p.strip() for p in parts]
            
            if not document_id or not question:
                return "Error: Both document ID and question are required."

            result = await rag_service.answer_query(question, document_id)
            
            if isinstance(result, dict):
                answer = result.get("answer", "No answer available")
                sources = result.get("sources", "")
                status = result.get("status", "unknown")
                
                if status == "error":
                    return f"Error: {answer}"
                elif status == "no_content":
                    return f"Document not found: {answer}"
                
                # Format response with sources if available
                if sources and len(sources.strip()) > 0:
                    return f"{answer}\n\n**Sources:**\n{sources}"
                return answer
            
            return str(result)
        except Exception as e:
            logger.error(f"Error in RAG chat tool: {e}")
            return f"Error in document chat: {str(e)}"


class BatchQuestionsTool(AsyncAgentTool):
    def __init__(self):
        super().__init__(
            "batch_questions",
            "Answer multiple questions about a document efficiently. Use when user provides multiple questions about the same document.",
            "Input: document_id|question1;question2;question3"
        )

    async def execute(self, batch_params: str) -> str:
        try:
            if "|" not in batch_params:
                return "Error: Please provide document_id and questions separated by |"
            
            document_id, questions_str = batch_params.split("|", 1)
            document_id = document_id.strip()
            questions = [q.strip() for q in questions_str.split(";") if q.strip()]
            
            if not document_id or not questions:
                return "Error: Document ID and at least one question are required."

            results = []
            for i, question in enumerate(questions, 1):
                try:
                    result = await rag_service.answer_query(question, document_id)
                    
                    if isinstance(result, dict):
                        answer = result.get("answer", "No answer available")
                    else:
                        answer = str(result)
                    
                    results.append(f"**Q{i}: {question}**\n{answer}")
                except Exception as e:
                    results.append(f"**Q{i}: {question}**\nError: {str(e)}")
            
            return "\n\n".join(results)
        except Exception as e:
            logger.error(f"Error in batch questions tool: {e}")
            return f"Error processing batch questions: {str(e)}"


class TranslateTool(AsyncAgentTool):
    def __init__(self):
        super().__init__(
            "translate_text",
            "Translate text between languages. Use when user requests translation.",
            "Input: source_lang|target_lang|text"
        )

    async def execute(self, translate_params: str) -> str:
        try:
            parts = translate_params.split("|", 2)
            if len(parts) != 3:
                return "Error: Please provide source_language, target_language, and text separated by |"
            
            source_lang, target_lang, text = [p.strip() for p in parts]
            
            if not all([source_lang, target_lang, text]):
                return "Error: Source language, target language, and text are all required."

            # Run in executor since translate_text is synchronous
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(None, translate_text, text, source_lang, target_lang)
            
            if "Error:" in result:
                return result
            
            return f"**Translation ({source_lang} → {target_lang}):**\n{result}"
        except Exception as e:
            logger.error(f"Error in translation tool: {e}")
            return f"Error in translation: {str(e)}"


class GenerateDocumentTool(AsyncAgentTool):
    def __init__(self):
        super().__init__(
            "generate_document",
            "Generate a legal document from a template. Use when user wants to create a new document.",
            "Input: template_name|template_data_json"
        )

    async def execute(self, gen_params: str) -> str:
        try:
            if "|" not in gen_params:
                return "Error: Please provide template_name and data separated by |"
            
            template_name, data_json = gen_params.split("|", 1)
            template_name = template_name.strip()
            data_json = data_json.strip()

            try:
                data = json.loads(data_json)
            except json.JSONDecodeError as e:
                return f"Error: Invalid JSON data provided: {str(e)}"

            result = await generate_document(template_name, data)
            
            if "Error:" in result:
                return result
            
            return f"**Generated Document ({template_name}):**\n\n{result}"
        except Exception as e:
            logger.error(f"Error in document generation tool: {e}")
            return f"Error generating document: {str(e)}"


class DocumentInfoTool(AsyncAgentTool):
    def __init__(self):
        super().__init__(
            "get_document_info",
            "Get metadata and information about a document. Use when user asks about document details or status.",
            "Input: document_id"
        )

    async def execute(self, document_id: str) -> str:
        try:
            if not document_id.strip():
                return "Error: Document ID is required."

            document_id = document_id.strip()
            
            # Get chunk count and status
            chunk_count = rag_service._get_document_chunk_count(document_id)
            status_info = rag_service.get_indexing_status()
            
            if chunk_count == 0:
                return f"Document '{document_id}' not found or not yet indexed."
            
            info = {
                "document_id": document_id,
                "chunk_count": chunk_count,
                "status": "indexed and available",
                "system_status": status_info
            }
            
            return f"**Document Information:**\n```json\n{json.dumps(info, indent=2)}\n```"
        except Exception as e:
            logger.error(f"Error in get document info tool: {e}")
            return f"Error getting document info: {str(e)}"


class GetTemplatesTool(AsyncAgentTool):
    def __init__(self):
        super().__init__(
            "get_available_templates",
            "Get list of available document templates. Use when user wants to know what types of documents can be generated.",
            "Input: none"
        )

    async def execute(self, _: str = "") -> str:
        try:
            template_dir = Path(__file__).parent.parent / "templates"
            if not template_dir.exists():
                return "Error: Templates directory not found."
            
            templates = [f.name for f in template_dir.glob("*.j2")]
            
            if not templates:
                return "No document templates are currently available."
            
            return f"**Available Document Templates:**\n" + "\n".join([f"• {template}" for template in templates])
        except Exception as e:
            logger.error(f"Error getting templates: {e}")
            return f"Error retrieving templates: {str(e)}"


class GetLanguagesTool(AsyncAgentTool):
    def __init__(self):
        super().__init__(
            "get_supported_languages",
            "Get list of supported languages for translation. Use when user asks what languages are available for translation.",
            "Input: none"
        )

    async def execute(self, _: str = "") -> str:
        try:
            languages = list(_INSTALLED_LANGUAGES.keys())
            if not languages:
                return "No translation languages are currently available."
            
            return f"**Supported Translation Languages:**\n" + "\n".join([f"• {lang}" for lang in sorted(languages)])
        except Exception as e:
            logger.error(f"Error getting languages: {e}")
            return f"Error retrieving supported languages: {str(e)}"


class GetStatusTool(AsyncAgentTool):
    def __init__(self):
        super().__init__(
            "get_system_status",
            "Get current system status including RAG service status. Use when user asks about system availability or status.",
            "Input: none"
        )

    async def execute(self, _: str = "") -> str:
        try:
            rag_status = rag_service.get_indexing_status()
            translation_status = len(_INSTALLED_LANGUAGES) > 0
            
            status = {
                "rag_service": rag_status,
                "translation_service": "available" if translation_status else "unavailable",
                "agent_service": "running"
            }
            
            return f"**System Status:**\n```json\n{json.dumps(status, indent=2)}\n```"
        except Exception as e:
            logger.error(f"Error getting system status: {e}")
            return f"Error retrieving system status: {str(e)}"


class CustomAsyncAgentExecutor:
    """Custom async agent executor that properly handles async tools."""
    
    def __init__(self, llm: ChatGoogleGenerativeAI, tools: List[AsyncAgentTool]):
        self.llm = llm
        self.tools = {tool.name: tool for tool in tools}
        self.max_iterations = 6
        
        # Create the planning prompt
        self.planning_prompt = ChatPromptTemplate.from_template("""
You are "Nyay Mitra", an expert legal AI assistant from India. You have access to various tools to help users with legal document processing and analysis.

**Your Identity & Capabilities:**
- Professional legal AI assistant specializing in Indian law
- Can analyze legal documents, answer questions, translate text, and generate documents
- Provide comprehensive assistance through intelligent tool selection
- Maintain conversational and helpful approach

**Available Tools:**
{tools_description}

**Critical Guidelines:**
1. **Legal Disclaimer**: ALWAYS include this disclaimer for legal matters: "This information is for educational purposes only. Please consult a qualified legal professional for advice specific to your situation."

2. **Tool Selection Strategy**:
   - For general legal questions → use general_chat
   - For document analysis → use document_analysis
   - For specific document questions → use rag_chat
   - For multiple questions → use batch_questions
   - For translations → use translate_text
   - For document generation → use generate_document
   - Combine tools when requests are complex

3. **Smart Reasoning**:
   - Always confirm document_id when working with documents
   - For workflow requests (analyze + translate), use multiple tools in sequence
   - If user asks about capabilities, explain available services
   - Handle errors gracefully and suggest alternatives

**User Request:** {user_input}

**Context Information:** {context}

**Task:** Analyze the user's request and determine what tools to use. Then provide a comprehensive response.

**Your Response Plan:**
1. First, understand what the user needs
2. Decide which tool(s) to use and in what order
3. Execute the tools
4. Provide a complete, helpful response
5. Add legal disclaimer if needed

Begin your response now:
""")

    async def execute(self, user_input: str, context: str = "") -> Dict[str, Any]:
        """Execute the agent with proper async tool handling."""
        try:
            tools_description = "\n".join([
                f"- {name}: {tool.description}" 
                for name, tool in self.tools.items()
            ])
            
            # Generate initial response with tool planning
            planning_response = await self.llm.ainvoke(
                self.planning_prompt.format_messages(
                    user_input=user_input,
                    context=context,
                    tools_description=tools_description
                )
            )
            
            initial_response = planning_response.content
            
            # Parse tool usage from the response
            tool_calls = self._extract_tool_calls(initial_response, user_input)
            
            tools_used = []
            intermediate_steps = []
            
            # Execute identified tools
            for tool_call in tool_calls:
                tool_name = tool_call["tool"]
                tool_input = tool_call["input"]
                
                if tool_name in self.tools:
                    logger.info(f"Executing tool: {tool_name} with input: {tool_input[:100]}...")
                    
                    try:
                        tool_result = await self.tools[tool_name].execute(tool_input)
                        tools_used.append(tool_name)
                        intermediate_steps.append({
                            "tool": tool_name,
                            "input": tool_input,
                            "output": tool_result
                        })
                        
                        # Update the response with tool results
                        initial_response = await self._integrate_tool_result(
                            initial_response, tool_name, tool_result, user_input
                        )
                        
                    except Exception as e:
                        logger.error(f"Error executing tool {tool_name}: {e}")
                        error_msg = f"Error executing {tool_name}: {str(e)}"
                        intermediate_steps.append({
                            "tool": tool_name,
                            "input": tool_input,
                            "error": error_msg
                        })
            
            # Add legal disclaimer if needed
            if self._needs_legal_disclaimer(user_input, initial_response):
                if "This information is for educational purposes only" not in initial_response:
                    initial_response += "\n\n*This information is for educational purposes only. Please consult a qualified legal professional for advice specific to your situation.*"
            
            return {
                "response": initial_response,
                "tools_used": tools_used,
                "intermediate_steps": intermediate_steps
            }
            
        except Exception as e:
            logger.error(f"Error in custom agent executor: {e}")
            return {
                "response": f"I encountered an error while processing your request: {str(e)}",
                "error": str(e),
                "tools_used": [],
                "intermediate_steps": []
            }

    def _extract_tool_calls(self, response: str, user_input: str) -> List[Dict[str, str]]:
        """Extract tool calls from LLM response or infer from user input."""
        tool_calls = []
        
        # Simple heuristic-based tool selection
        user_lower = user_input.lower()
        
        # Check for document ID in context
        doc_id_match = re.search(r'document[_\s]*id[:\s]*([a-f0-9\-]{36})', user_input, re.I)
        document_id = doc_id_match.group(1) if doc_id_match else None
        
        # Heuristic tool selection
        if any(word in user_lower for word in ['analyze', 'summary', 'summarize', 'what is this document', 'document about']):
            if document_id:
                tool_calls.append({"tool": "document_analysis", "input": document_id})
        
        elif any(word in user_lower for word in ['question', 'what', 'how', 'where', 'when', 'why']) and document_id:
            # Extract the actual question
            question = user_input
            tool_calls.append({"tool": "rag_chat", "input": f"{document_id}|{question}"})
        
        elif any(word in user_lower for word in ['translate', 'translation']):
            # Try to extract translation parameters
            # This is a simplified extraction - in practice, you'd want more sophisticated parsing
            if 'to hindi' in user_lower or 'in hindi' in user_lower:
                text_to_translate = re.sub(r'translate.*?to hindi|translate.*?in hindi', '', user_input, flags=re.I).strip()
                if text_to_translate:
                    tool_calls.append({"tool": "translate_text", "input": f"en|hi|{text_to_translate}"})
        
        elif any(word in user_lower for word in ['generate', 'create', 'document', 'template']):
            tool_calls.append({"tool": "get_available_templates", "input": ""})
        
        elif any(word in user_lower for word in ['languages', 'supported languages']):
            tool_calls.append({"tool": "get_supported_languages", "input": ""})
        
        elif any(word in user_lower for word in ['status', 'health', 'system']):
            tool_calls.append({"tool": "get_system_status", "input": ""})
        
        else:
            # Default to general chat for other queries
            tool_calls.append({"tool": "general_chat", "input": user_input})
        
        return tool_calls

    async def _integrate_tool_result(self, initial_response: str, tool_name: str, tool_result: str, user_input: str) -> str:
        """Integrate tool results into a coherent response."""
        
        integration_prompt = ChatPromptTemplate.from_template("""
Based on the user's request and the tool result, provide a coherent, helpful response.

User Request: {user_input}
Tool Used: {tool_name}
Tool Result: {tool_result}

Provide a natural, conversational response that incorporates the tool result appropriately:
""")
        
        try:
            integrated = await self.llm.ainvoke(
                integration_prompt.format_messages(
                    user_input=user_input,
                    tool_name=tool_name,
                    tool_result=tool_result
                )
            )
            return integrated.content
        except Exception as e:
            logger.error(f"Error integrating tool result: {e}")
            # Fallback to simple concatenation
            return f"{initial_response}\n\n**{tool_name.replace('_', ' ').title()} Result:**\n{tool_result}"

    def _needs_legal_disclaimer(self, user_input: str, response: str) -> bool:
        """Determine if legal disclaimer is needed."""
        legal_keywords = ['legal', 'law', 'advice', 'contract', 'document', 'analyze', 'suggest', 'case', 'court']
        return any(keyword in user_input.lower() or keyword in response.lower() for keyword in legal_keywords)


class AgentService:
    """Enhanced Agent Service with custom async implementation."""
    
    def __init__(self):
        self.llm = None
        self.agent_executor = None
        self.tools = []
        self.initialized = False

    async def initialize(self):
        """Initialize the agent with LLM and tools."""
        if self.initialized:
            return

        try:
            logger.info("Initializing Enhanced Agent Service with custom async executor...")
            
            # Initialize the LLM
            self.llm = ChatGoogleGenerativeAI(
                model="gemini-2.5-pro-latest",
                temperature=0.2,
                max_tokens=4096,
                google_api_key=settings.GEMINI_API_KEY
            )

            # Initialize async tools
            self.tools = [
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

            # Create custom async agent executor
            self.agent_executor = CustomAsyncAgentExecutor(self.llm, self.tools)

            self.initialized = True
            logger.info("Enhanced Agent Service initialized successfully with custom async executor")

        except Exception as e:
            logger.error(f"Failed to initialize Enhanced Agent Service: {e}")
            raise

    async def invoke(self, message: str, document_id: Optional[str] = None, session_id: Optional[str] = None) -> Dict[str, Any]:
        """Main method to invoke the agent with a user message."""
        if not self.initialized:
            await self.initialize()

        try:
            logger.info(f"Enhanced Agent processing message: {message[:100]}...")
            
            # Prepare context with document ID if provided
            context = ""
            if document_id:
                context = f"User is working with document ID: {document_id}"

            # Use custom async executor
            result = await self.agent_executor.execute(message, context)
            
            # Add session_id to response
            result["session_id"] = session_id

            logger.info("Enhanced Agent response generated successfully")
            return result

        except Exception as e:
            logger.error(f"Error in enhanced agent invocation: {e}")
            return {
                "response": f"I encountered an error while processing your request: {str(e)}",
                "error": str(e),
                "session_id": session_id,
                "tools_used": [],
                "intermediate_steps": []
            }

    def get_capabilities(self) -> Dict[str, Any]:
        """Return information about agent capabilities."""
        return {
            "name": "Nyay Mitra",
            "description": "Expert Legal AI Assistant from India",
            "tools": [
                {
                    "name": tool.name,
                    "description": tool.description
                }
                for tool in self.tools
            ],
            "model": "gemini-2.5-pro-latest",
            "max_iterations": 6,
            "features": [
                "General Legal Chat",
                "Document Analysis & Suggestions", 
                "RAG-based Document Q&A",
                "Batch Question Processing",
                "Text Translation",
                "Legal Document Generation",
                "System Information & Status",
                "Multi-step Reasoning",
                "Conversational Interface"
            ],
            "supported_languages": list(_INSTALLED_LANGUAGES.keys()),
            "disclaimer": "This is an AI assistant for informational purposes only. Always consult qualified legal professionals for specific legal advice."
        }


# Global instance
enhanced_agent_service = AgentService()