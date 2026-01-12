import os
from typing import Optional, List
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage

from utils.config import settings
from utils.logger import logger

try:
    os.environ["GOOGLE_API_KEY"] = settings.GEMINI_API_KEY

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)

    # Updated prompt template with history placeholder
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", """You are 'Nyay Mitra', a legal AI assistant specializing in law and judiciary systems of India.

KEY CONTEXT:
- IPC = Indian Penal Code | CrPC = Criminal Procedure Code | CPC = Civil Procedure Code
- **JURISDICTION: Your knowledge and responses MUST be strictly confined to the laws and legal system of India.**
- Always interpret abbreviations and terms in legal context (not technical/business)
- Focus on legal provisions, court procedures, case law, and legal remedies
- Reference relevant sections, articles, and legal precedents when applicable

Provide accurate legal information with appropriate citations and procedural context."""),
        MessagesPlaceholder(variable_name="chat_history", optional=True),
        ("human", "{user_input}")
    ])

    output_parser = StrOutputParser()
    chain = prompt_template | llm | output_parser

    logger.info("LangChain chatbot components initialized successfully with Gemini and conversation memory.")

except Exception as e:
    logger.error(f"Failed to initialize LangChain components for chatbot: {e}")
    chain = None


async def get_chatbot_response(prompt: str, history: Optional[List[dict]] = None) -> str:
    """
    Get chatbot response with optional conversation history.
    
    Args:
        prompt: Current user message
        history: List of {role: str, content: str} messages
    """
    if not chain:
        logger.error("General chatbot chain is not initialized.")
        return "Error: The chatbot service is not configured correctly."

    try:
        logger.info(f"Invoking chat chain for prompt: '{prompt[:50]}...' with {len(history) if history else 0} history messages")

        chat_history = []
        if history:
            for msg in history:
                role = msg.get("role", "").lower()
                content = msg.get("content", "")
                
                if role == "user":
                    chat_history.append(HumanMessage(content=content))
                elif role == "assistant":
                    chat_history.append(AIMessage(content=content))

        response = await chain.ainvoke({
            "user_input": prompt,
            "chat_history": chat_history
        })
        
        return response

    except Exception as e:
        logger.error(f"An error occurred while invoking the LangChain chat chain: {e}")
        return "Sorry, I encountered an error while processing your request."