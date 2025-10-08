from jinja2 import Environment, FileSystemLoader, select_autoescape, TemplateNotFound
from pathlib import Path
import typing as t
from datetime import datetime

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from utils.logger import logger
from utils.config import settings

# ============================================================================
# JINJA2 ENVIRONMENT SETUP
# ============================================================================

template_dir = Path(__file__).parent.parent / "templates"
try:
    jinja_env = Environment(
        loader=FileSystemLoader(template_dir),
        autoescape=select_autoescape(['html', 'xml', 'j2']),
        trim_blocks=True,
        lstrip_blocks=True
    )
    logger.info(f"✅ Jinja2 environment loaded from {template_dir}")
except Exception as e:
    logger.error(f"❌ Failed to load Jinja2 environment: {e}", exc_info=True)
    jinja_env = None

# ============================================================================
# AI SUMMARIZATION CHAIN SETUP
# ============================================================================

try:
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",  
        google_api_key=settings.GEMINI_API_KEY,
        temperature=0.3,
        max_tokens=2048
    )
    
    summarization_prompt = ChatPromptTemplate.from_messages([
        ("system", 
         "You are an expert legal assistant. Write a concise, professional legal summary "
         "based on the facts provided. Keep it formal, objective, and well-structured. "
         "Focus on key legal points, parties involved, and main issues. "
         "Format the summary in 2-3 clear paragraphs."),
        ("human", "Please summarize these facts for a legal document:\n\n{facts}")
    ])
    
    output_parser = StrOutputParser()
    summarization_chain = summarization_prompt | llm | output_parser
    
    logger.info("✅ AI summarization chain initialized")
except Exception as e:
    logger.error(f"⚠️ AI summarization unavailable: {e}")
    summarization_chain = None

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def preprocess_data(data: t.Dict[str, t.Any]) -> t.Dict[str, t.Any]:
    """
    Preprocess template data before rendering.
    - Strips whitespace from all string values
    - Handles missing fields gracefully
    - Adds default date if not provided
    """
    processed = {}
    
    for key, value in data.items():
        if isinstance(value, str):
            processed[key] = value.strip()
        else:
            processed[key] = value
    
    # Add current date if not provided
    if 'date' not in processed or not processed['date']:
        processed['date'] = datetime.now().strftime('%Y-%m-%d')
    
    return processed


def validate_required_fields(template_name: str, data: t.Dict[str, t.Any]) -> t.Tuple[bool, str]:
    """
    Validate that all required fields are present and non-empty.
    Returns (is_valid, error_message)
    """
    if not jinja_env:
        return False, "Template service not initialized"
    
    try:
        # Get template and extract variables
        from jinja2 import meta
        template_source = jinja_env.loader.get_source(jinja_env, template_name)[0]
        parsed_content = jinja_env.parse(template_source)
        required_vars = meta.find_undeclared_variables(parsed_content)
        
        # Check for missing required fields (excluding auto-generate fields)
        missing_fields = []
        auto_generate_fields = {'summary'}  # Fields that can be auto-generated
        
        for var in required_vars:
            if var not in auto_generate_fields:
                if var not in data or not str(data[var]).strip():
                    missing_fields.append(var)
        
        if missing_fields:
            return False, f"Missing required fields: {', '.join(missing_fields)}"
        
        return True, ""
        
    except Exception as e:
        logger.error(f"Validation error: {e}")
        return False, f"Validation failed: {str(e)}"

# ============================================================================
# MAIN DOCUMENT GENERATION FUNCTION
# ============================================================================

async def generate_document(template_name: str, data: t.Dict[str, t.Any]) -> str:
    """
    Generate a document from a Jinja2 template with provided data.
    
    Features:
    - AI auto-generation for summary field (if empty or "auto-generate")
    - Data preprocessing and validation
    - Comprehensive error handling
    
    Args:
        template_name: Name of the Jinja2 template file (e.g., 'legal_notice.j2')
        data: Dictionary of template variables and their values
        
    Returns:
        Generated document content as string, or error message starting with "Error:"
    """
    if not jinja_env:
        logger.error("❌ Jinja2 environment not initialized")
        return "Error: Document generation service is not properly configured."
    
    try:
        # Preprocess input data
        data = preprocess_data(data)
        
        # Validate template exists
        try:
            template = jinja_env.get_template(template_name)
        except TemplateNotFound:
            logger.error(f"❌ Template not found: '{template_name}'")
            return f"Error: Template '{template_name}' does not exist."
        
        # Handle AI auto-generation for summary field
        if data.get("summary") in ["auto-generate", "", None]:
            if not summarization_chain:
                logger.warning("⚠️ Auto-generation requested but AI unavailable")
                # Don't fail - just skip summary
                data["summary"] = ""
            else:
                # Check if case_facts exist
                facts = data.get("case_facts", "").strip()
                if facts:
                    logger.info("🤖 Generating AI summary...")
                    try:
                        generated_summary = await summarization_chain.ainvoke({"facts": facts})
                        data["summary"] = generated_summary.strip()
                        logger.info(f"✅ AI summary generated ({len(data['summary'])} chars)")
                    except Exception as e:
                        logger.error(f"⚠️ AI summarization failed: {e}")
                        # Don't fail - just leave summary empty
                        data["summary"] = ""
                else:
                    logger.info("ℹ️ No case_facts provided for auto-generation")
                    data["summary"] = ""
        
        # Validate required fields (after AI generation)
        is_valid, error_msg = validate_required_fields(template_name, data)
        if not is_valid:
            logger.error(f"❌ Validation failed: {error_msg}")
            return f"Error: {error_msg}"
        
        # Render the document
        rendered_document = template.render(data)
        
        logger.info(
            f"✅ Document generated: '{template_name}' "
            f"({len(rendered_document)} chars, {len(data)} fields)"
        )
        
        return rendered_document
        
    except TemplateNotFound:
        logger.error(f"❌ Template not found: '{template_name}'")
        return f"Error: Template '{template_name}' does not exist."
    except Exception as e:
        logger.error(f"❌ Document generation error: {e}", exc_info=True)
        return f"Error: Could not generate document. Details: {str(e)}"


# ============================================================================
# TEMPLATE DISCOVERY
# ============================================================================

def get_available_templates() -> t.List[str]:
    """Get list of all available template files."""
    try:
        template_files = sorted([f.name for f in template_dir.glob("*.j2")])
        logger.info(f"📋 Found {len(template_files)} templates")
        return template_files
    except Exception as e:
        logger.error(f"❌ Error reading templates: {e}")
        return []


def get_template_variables(template_name: str) -> t.Set[str]:
    """Extract all variables from a template."""
    if not jinja_env:
        return set()
    
    try:
        from jinja2 import meta
        template_source = jinja_env.loader.get_source(jinja_env, template_name)[0]
        parsed_content = jinja_env.parse(template_source)
        variables = meta.find_undeclared_variables(parsed_content)
        return variables
    except Exception as e:
        logger.error(f"❌ Error extracting variables from '{template_name}': {e}")
        return set()