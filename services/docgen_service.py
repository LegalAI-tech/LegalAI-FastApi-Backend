from jinja2 import Environment, FileSystemLoader, select_autoescape, TemplateNotFound
from pathlib import Path
import typing as t
from datetime import datetime

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser

from prompts.docgen import FACTS_SUMMARY_PROMPT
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
    
    output_parser = StrOutputParser()
    summarization_chain = FACTS_SUMMARY_PROMPT | llm | output_parser
    
    logger.info("✅ AI summarization chain initialized")
except Exception as e:
    logger.error(f"⚠️ AI summarization unavailable: {e}")
    summarization_chain = None

# ============================================================================
# TEMPLATES DRAFTED AGAINST THE PRE-1 JULY 2024 CRIMINAL CODES
# ============================================================================
# Shown to users as a generation warning until a lawyer revises each template
# for the BNS/BNSS. Kept ASCII-only: the Node backend strips other characters
# from the warning header.

LEGACY_CRIMINAL_CODE_TEMPLATES = {
    # template: (old code it cites, replacement, what decides which applies)
    'bail_application.j2':     ('CrPC', 'BNSS', 'proceedings started'),
    'cheque_bounce_notice.j2': ('CrPC', 'BNSS', 'proceedings started'),
    'settlement_deed.j2':      ('CrPC', 'BNSS', 'proceedings started'),
    'defamation_notice.j2':    ('IPC',  'BNS',  'offences committed'),
}

TEMPLATE_KNOWN_ISSUES = {
    'defamation_notice.j2': (
        "It also cites Section 356 IPC for defamation, which is incorrect: "
        "defamation is Sections 499-500 IPC, or Section 356 BNS."
    ),
}


def legacy_code_warning(template_name: str) -> t.Optional[str]:
    """Warning for templates that still cite IPC/CrPC sections, or None."""
    legacy = LEGACY_CRIMINAL_CODE_TEMPLATES.get(template_name)
    if not legacy:
        return None

    old_code, new_code, deciding_event = legacy
    warning = (
        f"This template cites {old_code} sections. For {deciding_event} on or after "
        f"1 July 2024, the {new_code} equivalents apply. Check every section before filing."
    )

    known_issue = TEMPLATE_KNOWN_ISSUES.get(template_name)
    return f"{warning} {known_issue}" if known_issue else warning


# ============================================================================
# CRITICAL FIELDS CONFIGURATION (2-TIER VALIDATION)
# ============================================================================

CRITICAL_FIELDS = {
    # Court Documents - Must have basic identification
    'affidavit.j2': [
        'deponent_name', 'deponent_address', 'facts_of_case', 
        'purpose_of_affidavit', 'verification_date'
    ],
    'vakalatnama.j2': [
        'court_name', 'case_type', 'case_number', 'case_year',
        'client_name', 'client_address', 'advocate_name', 'advocate_enrollment_no'
    ],
    'written_statement.j2': [
        'court_name', 'suit_number', 'year', 'plaintiff_name', 
        'defendant_name', 'defendant_address', 'verification_date'
    ],
    'bail_application.j2': [
        'court_name', 'applicant_name', 'applicant_address', 
        'fir_number', 'fir_date', 'sections_charged', 'bail_type',
        'bail_amount', 'verification_date'
    ],
    'writ_petition.j2': [
        'court_name', 'petition_year', 'article_invoked', 'petitioner_name',
        'petitioner_address', 'respondent_1_name', 'impugned_order_date',
        'verification_date'
    ],
    
    # Legal Notices - Must have parties and subject
    'legal_notice.j2': [
        'date', 'recipient_name', 'client_name', 'subject_matter',
        'case_facts', 'resolution_period_days', 'advocate_name'
    ],
    'cheque_bounce_notice.j2': [
        'notice_date', 'drawer_name', 'drawer_address_line1', 'drawer_city',
        'payee_name', 'cheque_number', 'cheque_date', 'cheque_amount',
        'bank_name', 'dishonour_date', 'dishonour_reason', 'advocate_name'
    ],
    'defamation_notice.j2': [
        'notice_date', 'defamer_name', 'client_name', 'defamation_date',
        'defamatory_content', 'defamation_medium', 'advocate_name',
        'compensation_amount'
    ],
    'consumer_complaint_notice.j2': [
        'notice_date', 'opposite_party_name', 'complainant_name',
        'transaction_date', 'transaction_amount', 'deficiency_description',
        'advocate_name'
    ],
    
    # Legal Agreements - Must have parties and key terms
    'settlement_deed.j2': [
        'agreement_date', 'agreement_place', 'party_a_name', 'party_a_address',
        'party_b_name', 'party_b_address', 'dispute_subject_matter'
    ],
    'power_of_attorney.j2': [
        'principal_name', 'principal_address', 'attorney_name',
        'attorney_address', 'poa_purpose', 'execution_date'
    ],
    'contract_agreement.j2': [
        'agreement_date', 'party_first_name', 'party_first_address',
        'party_second_name', 'party_second_address', 'scope_of_work',
        'contract_amount', 'commencement_date'
    ],
    'loan_agreement.j2': [
        'agreement_date', 'lender_name', 'lender_address', 'borrower_name',
        'borrower_address', 'loan_amount', 'loan_purpose', 'interest_rate_percentage',
        'repayment_terms', 'disbursement_date'
    ],
    'rent_agreement.j2': [
        'agreement_date', 'landlord_name', 'landlord_address', 'tenant_name',
        'property_address', 'monthly_rent', 'security_deposit', 'lease_start_date',
        'lease_period_months'
    ],
}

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


def validate_critical_fields(template_name: str, data: t.Dict[str, t.Any]) -> t.Tuple[bool, str, t.List[str]]:
    """
    Validate only critical fields (Tier 1 validation).
    Optional fields are allowed to be missing and will be filled with placeholders.
    
    Returns:
        (is_valid, error_message, missing_critical_fields)
    """
    if template_name not in CRITICAL_FIELDS:
        # No critical fields defined - allow generation
        return True, "", []
    
    critical_fields = CRITICAL_FIELDS[template_name]
    missing_critical = []
    
    for field in critical_fields:
        if field not in data or not str(data.get(field, '')).strip():
            missing_critical.append(field)
    
    if missing_critical:
        field_list = ", ".join([f"'{f}'" for f in missing_critical])
        return False, f"Critical fields missing: {field_list}", missing_critical
    
    return True, "", []


def generate_placeholder(field_name: str) -> t.Union[str, int, float]:
    """
    Generate user-friendly placeholder based on field name.
    CRITICAL: Returns appropriate types for fields used in comparisons.
    """
    field_lower = field_name.lower()
    
    # ========================================================================
    # NUMERIC FIELDS - Return actual numbers for Jinja2 comparisons
    # ========================================================================
    numeric_fields_with_defaults = {
        # Fields used in >= or > comparisons in templates
        'number_of_sureties': 0,           # Used in: {% if number_of_sureties >= 2 %}
        'number_of_installments': 0,
        'approximate_views': 0,
        'affected_persons_count': 0,
        'days_in_custody': 0,
        'police_custody_days': 0,
        'judicial_custody_days': 0,
        'grace_period_days': 0,
        'lease_period_months': 0,
        'termination_notice_months': 0,
        'termination_notice_days': 0,
        
        # Age fields - default to safe number
        'age': 30,
        'applicant_age': 30,
        'petitioner_age': 30,
        'client_age': 30,
        'lender_age': 30,
        'borrower_age': 30,
        'landlord_age': 30,
        'tenant_age': 30,
        'principal_age': 30,
        'attorney_age': 30,
        'party_a_age': 30,
        'party_b_age': 30,
        'deponent_age': 30,
        
        # Year fields
        'year': 2025,
        'petition_year': 2025,
        'case_year': 2025,
        
        # Amount fields - return 0 for safe comparison
        'amount': 0,
        'monthly_rent': 0,
        'security_deposit': 0,
        'loan_amount': 0,
        'cheque_amount': 0,
        'settlement_amount': 0,
        'compensation_amount': 0,
        'bail_amount': 0,
        'contract_amount': 0,
        'transaction_amount': 0,
        'interest_rate_percentage': 0,
        'penal_interest_rate': 0,
        'interest_rate': 0,
    }
    
    # Check if this is a numeric field that needs a real number
    if field_lower in numeric_fields_with_defaults:
        return numeric_fields_with_defaults[field_lower]
    
    # Check for _amount or _rate suffixes
    if field_lower.endswith('_amount') or field_lower.endswith('_rate'):
        return 0
    
    # ========================================================================
    # STRING PLACEHOLDERS - For display/output only
    # ========================================================================
    
    # Signature lines
    if 'signature' in field_lower or field_name.endswith('_name'):
        return "_" * 30
    
    # Dates - return placeholder string
    if 'date' in field_lower:
        return "[DATE: DD/MM/YYYY]"
    
    # Numbers (display only, not used in comparisons)
    if field_lower.endswith(('_number', '_no', '_count', '_pincode', '_code')):
        return "[NUMBER: _____]"
    
    # Addresses
    if 'address' in field_lower:
        return "[ADDRESS TO BE FILLED]"
    
    # Long text fields
    if any(word in field_lower for word in ['description', 'details', 'facts', 'grounds', 
                                              'allegations', 'reply', 'statement', 'para']):
        return f"\n[{field_name.replace('_', ' ').upper()} TO BE FILLED]\n"
    
    # Default: readable field name in brackets
    return f"[{field_name.replace('_', ' ').upper()}]"


# ============================================================================
# UPDATED: add_placeholders_for_missing_fields() with type safety
# ============================================================================

def add_placeholders_for_missing_fields(
    template_name: str, 
    data: t.Dict[str, t.Any]
) -> t.Tuple[t.Dict[str, t.Any], t.List[str], int]:
    """
    Add placeholder values for missing optional template variables.
    FIXED: Now returns appropriate types (numbers for comparisons, strings for display).
    
    Returns:
        (enhanced_data, missing_field_names, total_fields)
    """
    if not jinja_env:
        return data, [], 0
    
    try:
        from jinja2 import meta
        
        # Get all variables from template
        template_source = jinja_env.loader.get_source(jinja_env, template_name)[0]
        parsed_content = jinja_env.parse(template_source)
        all_variables = meta.find_undeclared_variables(parsed_content)
        
        # Add placeholders for missing fields
        enhanced_data = data.copy()
        missing_fields = []
        
        # Fields that can be auto-generated (don't need placeholders)
        auto_fields = {'summary'}
        
        for var in all_variables:
            if var in auto_fields:
                continue
                
            # Check if field is missing or empty
            if var not in enhanced_data or not str(enhanced_data.get(var, '')).strip():
                # Generate appropriate placeholder (may be number or string)
                placeholder = generate_placeholder(var)
                enhanced_data[var] = placeholder
                missing_fields.append(var)
                
                # Log for debugging
                placeholder_type = type(placeholder).__name__
                logger.debug(f"Field '{var}' filled with {placeholder_type} placeholder: {placeholder}")
        
        total_fields = len(all_variables)
        
        logger.info(
            f"📝 Template '{template_name}': "
            f"{len(missing_fields)} fields filled with placeholders, "
            f"{total_fields - len(missing_fields)}/{total_fields} provided"
        )
        
        return enhanced_data, missing_fields, total_fields
        
    except Exception as e:
        logger.warning(f"⚠️ Could not add placeholders: {e}")
        return data, [], 0

def calculate_completion_percentage(
    total_fields: int, 
    missing_fields: int, 
    critical_missing: int
) -> int:
    """Calculate document completion percentage."""
    if total_fields == 0:
        return 100
    
    # Critical fields have higher weight
    completed = total_fields - missing_fields
    return int((completed / total_fields) * 100)

# ============================================================================
# MAIN DOCUMENT GENERATION FUNCTION
# ============================================================================

async def generate_document(
    template_name: str, 
    data: t.Dict[str, t.Any]
) -> t.Dict[str, t.Any]:
    """
    Generate a document from a Jinja2 template with provided data.
    
    Features:
    - 2-Tier Validation: Only critical fields required, optional fields use placeholders
    - AI auto-generation for summary field (if empty or "auto-generate")
    - Automatic placeholder injection for missing optional fields
    - Comprehensive error handling
    - Returns metadata about document completeness
    
    Args:
        template_name: Name of the Jinja2 template file (e.g., 'legal_notice.j2')
        data: Dictionary of template variables and their values
        
    Returns:
        Dictionary with:
        - document_content: Generated document as string
        - status: "complete" or "incomplete"
        - missing_fields: List of field names that were filled with placeholders
        - critical_fields_missing: List of critical fields missing (if any)
        - completion_percentage: 0-100 indicating how complete the document is
        - total_fields: Total number of fields in template
        - fields_provided: Number of fields provided by user
        - error: Error message if generation failed
    """
    if not jinja_env:
        logger.error("❌ Jinja2 environment not initialized")
        return {
            "error": "Document generation service is not properly configured.",
            "status": "error"
        }
    
    try:
        # Preprocess input data
        data = preprocess_data(data)
        
        # Validate template exists
        try:
            template = jinja_env.get_template(template_name)
        except TemplateNotFound:
            logger.error(f"❌ Template not found: '{template_name}'")
            return {
                "error": f"Template '{template_name}' does not exist.",
                "status": "error"
            }
        
        # TIER 1 VALIDATION: Check critical fields only
        is_valid, error_msg, critical_missing = validate_critical_fields(template_name, data)
        if not is_valid:
            logger.error(f"❌ Critical validation failed: {error_msg}")
            return {
                "error": error_msg,
                "status": "error",
                "critical_fields_missing": critical_missing
            }
        
        # Handle AI auto-generation for summary field
        if data.get("summary") in ["auto-generate", "", None]:
            if not summarization_chain:
                logger.warning("⚠️ Auto-generation requested but AI unavailable")
                data["summary"] = "[AI SUMMARY - SERVICE UNAVAILABLE]"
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
                        data["summary"] = "[AI SUMMARY GENERATION FAILED]"
                else:
                    logger.info("ℹ️ No case_facts provided for auto-generation")
                    data["summary"] = "[SUMMARY TO BE FILLED]"
        
        # TIER 2: Add placeholders for missing optional fields
        enhanced_data, missing_fields, total_fields = add_placeholders_for_missing_fields(
            template_name, 
            data
        )
        
        # Calculate metadata
        fields_provided = total_fields - len(missing_fields)
        completion_pct = calculate_completion_percentage(
            total_fields, 
            len(missing_fields), 
            len(critical_missing)
        )
        
        # Render the document
        rendered_document = template.render(enhanced_data)
        
        # Determine status
        status = "complete" if len(missing_fields) == 0 else "incomplete"
        
        logger.info(
            f"✅ Document generated: '{template_name}' "
            f"({len(rendered_document)} chars, "
            f"{fields_provided}/{total_fields} fields, "
            f"{completion_pct}% complete)"
        )
        
        warnings = [
            (
                f"⚠️ Document is incomplete: {len(missing_fields)} field(s) need to be filled. "
                f"Review placeholders marked with [FIELD NAME] before final submission."
            ) if status == "incomplete" else None,
            legacy_code_warning(template_name),
        ]

        # Return comprehensive result
        return {
            "document_content": rendered_document,
            "status": status,
            "missing_fields": missing_fields,
            "critical_fields_missing": [],
            "completion_percentage": completion_pct,
            "total_fields": total_fields,
            "fields_provided": fields_provided,
            "warning": " ".join(w for w in warnings if w) or None
        }
        
    except TemplateNotFound:
        logger.error(f"❌ Template not found: '{template_name}'")
        return {
            "error": f"Template '{template_name}' does not exist.",
            "status": "error"
        }
    except Exception as e:
        logger.error(f"❌ Document generation error: {e}", exc_info=True)
        return {
            "error": f"Could not generate document. Details: {str(e)}",
            "status": "error"
        }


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


def get_critical_fields(template_name: str) -> t.List[str]:
    """Get list of critical fields for a template."""
    return CRITICAL_FIELDS.get(template_name, [])