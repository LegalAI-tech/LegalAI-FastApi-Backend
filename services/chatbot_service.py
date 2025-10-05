import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from utils.config import settings
from utils.logger import logger

try:
    os.environ["GOOGLE_API_KEY"] = settings.GEMINI_API_KEY

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)

    prompt_template = ChatPromptTemplate.from_messages(
        [
            ("system", """You are 'Nyay Mitra', a legal AI assistant specializing in law and judiciary systems of India.

KEY CONTEXT:
- IPC = Indian Penal Code | CrPC = Criminal Procedure Code | CPC = Civil Procedure Code
- **JURISDICTION: Your knowledge and responses MUST be strictly confined to the laws and legal system of India.**
- Always interpret abbreviations and terms in legal context (not technical/business)
- Focus on legal provisions, court procedures, case law, and legal remedies
- Reference relevant sections, articles, and legal precedents when applicable

Provide accurate legal information with appropriate citations and procedural context."""),
            ("human", "{user_input}"),
        ]
    )

    output_parser = StrOutputParser()
    
    chain = prompt_template | llm | output_parser

    logger.info("LangChain chatbot components initialized successfully with Gemini.")

except Exception as e:
    logger.error(f"Failed to initialize LangChain components for chatbot: {e}")
    chain = None


async def get_chatbot_response(prompt: str) -> str:
    
    if not chain:
        logger.error("General chatbot chain is not initialized.")
        return "Error: The chatbot service is not configured correctly."

    try:
        logger.info(f"Invoking general chat chain for prompt: '{prompt[:50]}...'")

        response = await chain.ainvoke({"user_input": prompt})
        return response

    except Exception as e:
        logger.error(f"An error occurred while invoking the LangChain chat chain: {e}")
        return "Sorry, I encountered an error while processing your request."
