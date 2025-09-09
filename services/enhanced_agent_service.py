"""
Enhanced Agent Service that integrates directly with existing backend services.
Compatible with existing FastAPI architecture and service patterns.
"""

import asyncio
import json
from typing import Dict, List, Any, Optional, Union
from pathlib import Path

from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

# Import existing services directly
from services.chatbot_service import get_chatbot_response
from services.rag_service import rag_service
from services.translate_service import translate_text, _INSTALLED_LANGUAGES
from services.docgen_service import generate_document
from services.legal_service import classify_document_with_hf
from utils.logger import logger
from utils.config import settings


# Pydantic models for structured tool parameters
class DocumentAnalysisParams(BaseModel):
    document_id: str = Field(..., description="The document ID to analyze")

class RagChatParams(BaseModel):
    document_id: str = Field(..., description="The document ID to query")
    question: str = Field(..., description="The question to ask about the document")

class TranslateParams(BaseModel):
    text: str = Field(..., description="Text to translate")
    source_language: str = Field(..., description="Source language code")
    target_language: str = Field(..., description="Target language code")

class GenerateDocumentParams(BaseModel):
    template_name: str = Field(..., description="Template name (e.g., 'legal_notice.j2')")
    data: Dict[str, Any] = Field(..., description="Template data")

class BatchQuestionsParams(BaseModel):
    document_id: str = Field(..., description="The document ID to query")
    questions: List[str] = Field(..., description="List of questions to ask")

class DocumentUploadParams(BaseModel):
    file_content: bytes = Field(..., description="File content as bytes")
    filename: str = Field(..., description="Original filename")

class GeneralChatParams(BaseModel):
    prompt: str = Field(..., description="User's general question")

class DocumentInfoParams(BaseModel):
    document_id: str = Field(..., description="Document ID to get info about")


class AgentService:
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
            logger.info("Initializing Enhanced Agent Service...")
            
            # Initialize the LLM
            self.llm = ChatGoogleGenerativeAI(
                model="gemini-2.5-pro-latest",
                temperature=0.2,
                max_tokens=4096,
                google_api_key=settings.GEMINI_API_KEY
            )

            # Define tools that integrate with existing services
            self.tools = [
                Tool(
                    name="general_chat",
                    description="Answer general questions not related to specific documents. Use when user asks general legal questions, definitions, or explanations not requiring document context.",
                    func=self._general_chat
                ),
                Tool(
                    name="document_analysis",
                    description="Get comprehensive analysis and suggestions for a legal document. Use when user asks for document analysis, summary, suggestions, or wants to understand what a document contains. Input: document_id",
                    func=self._analyze_document
                ),
                Tool(
                    name="rag_chat",
                    description="Answer specific questions about a document using RAG. Use when user asks specific questions about document content or needs detailed answers from the document. Input: document_id,question (separated by |)",
                    func=self._rag_chat
                ),
                Tool(
                    name="batch_questions",
                    description="Answer multiple questions about a document efficiently. Use when user provides multiple questions about the same document. Input: document_id,question1;question2;question3 (separated by | and ;)",
                    func=self._batch_questions
                ),
                Tool(
                    name="translate_text",
                    description="Translate text between languages. Use when user requests translation. Input: source_lang,target_lang,text (separated by |)",
                    func=self._translate_text
                ),
                Tool(
                    name="generate_document",
                    description="Generate a legal document from a template. Use when user wants to create a new document. Input: template_name,template_data_json (separated by |)",
                    func=self._generate_document
                ),
                Tool(
                    name="get_document_info",
                    description="Get metadata and information about a document. Use when user asks about document details or status. Input: document_id",
                    func=self._get_document_info
                ),
                Tool(
                    name="get_available_templates",
                    description="Get list of available document templates. Use when user wants to know what types of documents can be generated.",
                    func=self._get_templates
                ),
                Tool(
                    name="get_supported_languages",
                    description="Get list of supported languages for translation. Use when user asks what languages are available for translation.",
                    func=self._get_languages
                ),
                Tool(
                    name="get_system_status",
                    description="Get current system status including RAG service status. Use when user asks about system availability or status.",
                    func=self._get_status
                )
            ]

            # Create enhanced agent prompt
            agent_prompt = PromptTemplate.from_template("""
You are "Nyay Mitra", an expert legal AI assistant from India with access to various tools for legal document processing.

**Your Identity & Capabilities:**
- Professional legal AI assistant specializing in Indian law
- Can analyze legal documents, answer questions, translate text, and generate documents
- Provide comprehensive assistance through intelligent tool selection
- Maintain conversational and helpful approach

**Critical Guidelines:**
1. **Legal Disclaimer**: ALWAYS include this disclaimer for legal matters: "This information is for educational purposes only. Please consult a qualified legal professional for advice specific to your situation."

2. **Tool Usage Strategy**:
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

4. **Response Quality**:
   - Be conversational and professional
   - Provide detailed explanations when helpful
   - Ask clarifying questions if requests are ambiguous
   - Structure responses clearly with headings when appropriate

**Available Tools:** {tools}
**Tool Names:** {tool_names}

**Current Conversation:**
Human: {input}

**Your Reasoning Process:**
{agent_scratchpad}

Think step by step: What does the user need? Which tools should I use? How can I provide the most helpful response?
""")

            # Create the ReAct agent
            agent = create_react_agent(
                llm=self.llm,
                tools=self.tools,
                prompt=agent_prompt
            )

            # Create the agent executor
            self.agent_executor = AgentExecutor(
                agent=agent,
                tools=self.tools,
                verbose=True,
                handle_parsing_errors=True,
                max_iterations=6,
                return_intermediate_steps=True,
                early_stopping_method="generate"
            )

            self.initialized = True
            logger.info("Enhanced Agent Service initialized successfully")

        except Exception as e:
            logger.error(f"Failed to initialize Enhanced Agent Service: {e}")
            raise

    # Tool implementation methods using existing services
    
    def _general_chat(self, prompt: str) -> str:
        """Handle general chat using existing chatbot service."""
        try:
            if not prompt.strip():
                return "Error: Please provide a question."
            
            # Use asyncio to call async service
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # Create task for nested async
                import nest_asyncio
                nest_asyncio.apply()
                result = loop.run_until_complete(get_chatbot_response(prompt.strip()))
            else:
                result = asyncio.run(get_chatbot_response(prompt.strip()))
            
            return result
        except Exception as e:
            logger.error(f"Error in general chat tool: {e}")
            return f"I encountered an error processing your question: {str(e)}"

    def _analyze_document(self, document_id: str) -> str:
        """Analyze document using existing RAG service."""
        try:
            if not document_id.strip():
                return "Error: Document ID is required for analysis."
            
            loop = asyncio.get_event_loop()
            if loop.is_running():
                import nest_asyncio
                nest_asyncio.apply()
                result = loop.run_until_complete(
                    rag_service.get_suggestions_for_document(document_id.strip())
                )
            else:
                result = asyncio.run(
                    rag_service.get_suggestions_for_document(document_id.strip())
                )
            
            return result
        except Exception as e:
            logger.error(f"Error in document analysis tool: {e}")
            return f"Error analyzing document: {str(e)}"

    def _rag_chat(self, query_params: str) -> str:
        """Chat with document using existing RAG service."""
        try:
            if "|" not in query_params:
                return "Error: Please provide document_id and question separated by |"
            
            parts = query_params.split("|", 1)
            if len(parts) != 2:
                return "Error: Please provide document_id and question separated by |"
            
            document_id, question = [p.strip() for p in parts]
            
            if not document_id or not question:
                return "Error: Both document ID and question are required."

            loop = asyncio.get_event_loop()
            if loop.is_running():
                import nest_asyncio
                nest_asyncio.apply()
                result = loop.run_until_complete(
                    rag_service.answer_query(question, document_id)
                )
            else:
                result = asyncio.run(
                    rag_service.answer_query(question, document_id)
                )
            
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

    def _batch_questions(self, batch_params: str) -> str:
        """Handle multiple questions using existing RAG service."""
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
                    loop = asyncio.get_event_loop()
                    if loop.is_running():
                        import nest_asyncio
                        nest_asyncio.apply()
                        result = loop.run_until_complete(
                            rag_service.answer_query(question, document_id)
                        )
                    else:
                        result = asyncio.run(
                            rag_service.answer_query(question, document_id)
                        )
                    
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

    def _translate_text(self, translate_params: str) -> str:
        """Translate text using existing translation service."""
        try:
            parts = translate_params.split("|", 2)
            if len(parts) != 3:
                return "Error: Please provide source_language, target_language, and text separated by |"
            
            source_lang, target_lang, text = [p.strip() for p in parts]
            
            if not all([source_lang, target_lang, text]):
                return "Error: Source language, target language, and text are all required."

            result = translate_text(text, source_lang, target_lang)
            
            if "Error:" in result:
                return result
            
            return f"**Translation ({source_lang} → {target_lang}):**\n{result}"
        except Exception as e:
            logger.error(f"Error in translation tool: {e}")
            return f"Error in translation: {str(e)}"

    def _generate_document(self, gen_params: str) -> str:
        """Generate document using existing document generation service."""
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

            loop = asyncio.get_event_loop()
            if loop.is_running():
                import nest_asyncio
                nest_asyncio.apply()
                result = loop.run_until_complete(
                    generate_document(template_name, data)
                )
            else:
                result = asyncio.run(
                    generate_document(template_name, data)
                )
            
            if "Error:" in result:
                return result
            
            return f"**Generated Document ({template_name}):**\n\n{result}"
        except Exception as e:
            logger.error(f"Error in document generation tool: {e}")
            return f"Error generating document: {str(e)}"

    def _get_document_info(self, document_id: str) -> str:
        """Get document information using existing RAG service."""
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

    def _get_templates(self, _: str = "") -> str:
        """Get available document templates."""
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

    def _get_languages(self, _: str = "") -> str:
        """Get supported translation languages."""
        try:
            languages = list(_INSTALLED_LANGUAGES.keys())
            if not languages:
                return "No translation languages are currently available."
            
            return f"**Supported Translation Languages:**\n" + "\n".join([f"• {lang}" for lang in sorted(languages)])
        except Exception as e:
            logger.error(f"Error getting languages: {e}")
            return f"Error retrieving supported languages: {str(e)}"

    def _get_status(self, _: str = "") -> str:
        """Get system status."""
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

    async def invoke(self, message: str, document_id: Optional[str] = None, session_id: Optional[str] = None) -> Dict[str, Any]:
        """Main method to invoke the agent with a user message."""
        if not self.initialized:
            await self.initialize()

        try:
            logger.info(f"Enhanced Agent processing message: {message[:100]}...")
            
            # Prepare input with context
            agent_input = message
            if document_id:
                agent_input += f"\n\n[Context: User is working with document ID: {document_id}]"

            # Invoke the agent
            result = await self.agent_executor.ainvoke({
                "input": agent_input
            })

            # Process and format response
            response_text = result.get("output", "I apologize, but I couldn't generate a proper response.")
            
            # Add legal disclaimer for legal-related responses
            if any(keyword in message.lower() for keyword in ['legal', 'law', 'advice', 'contract', 'document', 'analyze', 'suggest']):
                if "This information is for educational purposes only" not in response_text:
                    response_text += "\n\n*This information is for educational purposes only. Please consult a qualified legal professional for advice specific to your situation.*"

            response = {
                "response": response_text,
                "intermediate_steps": result.get("intermediate_steps", []),
                "session_id": session_id,
                "tools_used": [step[0].tool for step in result.get("intermediate_steps", []) if hasattr(step[0], 'tool')]
            }

            logger.info("Enhanced Agent response generated successfully")
            return response

        except Exception as e:
            logger.error(f"Error in enhanced agent invocation: {e}")
            return {
                "response": f"I encountered an error while processing your request: {str(e)}",
                "error": str(e),
                "session_id": session_id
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