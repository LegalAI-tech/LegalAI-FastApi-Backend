from jinja2 import Environment, FileSystemLoader, select_autoescape, TemplateNotFound
from pathlib import Path
import typing as t

# LangChain components for the auto-generation feature
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from utils.logger import logger
from utils.config import settings

# Jinja2 Environment Setup
template_dir = Path(__file__).parent.parent / "templates"
try:
    jinja_env = Environment(
        loader=FileSystemLoader(template_dir),
        autoescape=select_autoescape(['html', 'xml', 'j2']),
        trim_blocks=True,
        lstrip_blocks=True
    )
    logger.info(f"Jinja2 environment loaded successfully from {template_dir}")
except Exception as e:
    logger.error(f"Failed to load Jinja2 environment: {e}", exc_info=True)
    jinja_env = None

# LangChain Setup for Auto-Generation
try:
    llm = ChatGoogleGenerativeAI(model="gemini-pro", google_api_key=settings.GEMINI_API_KEY)
    
    summarization_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert legal assistant. Your task is to write a concise, professional legal summary based on the facts provided."),
        ("human", "Please summarize the following facts for a legal document:\n\n{facts}")
    ])
    
    output_parser = StrOutputParser()
    
    summarization_chain = summarization_prompt | llm | output_parser
    logger.info("Document summarization chain initialized successfully.")
except Exception as e:
    logger.error(f"Failed to initialize summarization chain: {e}")
    summarization_chain = None


async def generate_document(template_name: str, data: t.Dict[str, t.Any]) -> str:
    if not jinja_env:
        return "Error: Document generation service is not properly configured."

    try:
        if data.get("summary") == "auto-generate":
            if not summarization_chain:
                return "Error: The summarization AI service is not available."
            
            logger.info("Auto-generating document summary using LangChain...")
            facts = data.get("case_facts", "No facts were provided for summarization.")
            
            generated_summary = await summarization_chain.ainvoke({"facts": facts})
            data["summary"] = generated_summary 

        template = jinja_env.get_template(template_name)
        rendered_document = template.render(data)
        logger.info(f"Successfully rendered document from template '{template_name}'.")
        return rendered_document

    except TemplateNotFound:
        logger.error(f"Document generation failed: Template '{template_name}' not found.")
        return f"Error: The requested document template '{template_name}' does not exist."
    except Exception as e:
        logger.error(f"An error occurred during document generation: {e}", exc_info=True)
        return f"Error: Could not generate document. Details: {e}"