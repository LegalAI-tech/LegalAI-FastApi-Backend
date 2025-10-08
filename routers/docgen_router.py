from fastapi import APIRouter, HTTPException, status, Path as FastAPIPath
from pydantic import BaseModel, Field
import typing as t

from services.docgen_service import (
    generate_document, 
    jinja_env,
    get_available_templates,
    get_template_variables
)
from utils.logger import logger

router = APIRouter()

# ============================================================================
# PYDANTIC MODELS
# ============================================================================

class DocGenRequest(BaseModel):
    """Request body for document generation."""
    template_name: str = Field(..., description="Template filename", examples=["legal_notice.j2"])
    data: t.Dict[str, t.Any] = Field(..., description="Template data")

class DocGenResponse(BaseModel):
    """Response with generated document."""
    document_content: str
    template_used: str
    fields_populated: int
    ai_generated_fields: t.List[str] = []

class TemplateListResponse(BaseModel):
    """List of available templates."""
    available_templates: t.List[str]
    total_count: int

class FieldSchema(BaseModel):
    """Schema for a template field."""
    name: str
    required: bool = True
    field_type: str = "text"
    description: str = ""
    placeholder: str = ""

class TemplateSchemaResponse(BaseModel):
    """Template field requirements."""
    template_name: str
    required_fields: t.List[FieldSchema]
    total_fields: int
    supports_auto_generation: bool = False

class TemplateInfo(BaseModel):
    """Template metadata."""
    name: str
    display_name: str
    description: str
    category: str
    icon: str = "📄"

class TemplateDetailResponse(BaseModel):
    """Complete template information."""
    template_info: TemplateInfo
    schema: TemplateSchemaResponse

# ============================================================================
# TEMPLATE METADATA - 14 LAWYER-FOCUSED TEMPLATES
# ============================================================================

TEMPLATE_METADATA = {
    # Court Documents (5 templates)
    'affidavit.j2': {
        'display_name': 'Affidavit',
        'description': 'Sworn statement of facts for court proceedings or official purposes',
        'category': 'Court Documents',
        'icon': '📜'
    },
    'vakalatnama.j2': {
        'display_name': 'Vakalatnama',
        'description': 'Power of attorney to advocate for legal representation in court',
        'category': 'Court Documents',
        'icon': '⚖️'
    },
    'written_statement.j2': {
        'display_name': 'Written Statement',
        'description': 'Defendant\'s reply to plaintiff\'s claims under Order VIII Rule 1 CPC',
        'category': 'Court Documents',
        'icon': '📋'
    },
    'bail_application.j2': {
        'display_name': 'Bail Application',
        'description': 'Application for anticipatory/regular bail under CrPC',
        'category': 'Court Documents',
        'icon': '🔓'
    },
    'writ_petition.j2': {
        'display_name': 'Writ Petition',
        'description': 'Constitutional remedy under Article 32/226 for fundamental rights violation',
        'category': 'Court Documents',
        'icon': '⚖️'
    },
    
    # Legal Notices (4 templates)
    'legal_notice.j2': {
        'display_name': 'Legal Notice - General',
        'description': 'Formal legal notice for breach of contract, payment defaults, or disputes',
        'category': 'Legal Notices',
        'icon': '📨'
    },
    'cheque_bounce_notice.j2': {
        'display_name': 'Cheque Bounce Notice (Section 138)',
        'description': 'Statutory notice under Section 138 of Negotiable Instruments Act',
        'category': 'Legal Notices',
        'icon': '💳'
    },
    'defamation_notice.j2': {
        'display_name': 'Defamation Notice',
        'description': 'Legal notice for defamation under Sections 499-500 IPC and civil law',
        'category': 'Legal Notices',
        'icon': '🗣️'
    },
    'consumer_complaint_notice.j2': {
        'display_name': 'Consumer Complaint Notice',
        'description': 'Pre-complaint notice under Consumer Protection Act, 2019',
        'category': 'Legal Notices',
        'icon': '🛡️'
    },
    
    # Legal Agreements (5 templates)
    'settlement_deed.j2': {
        'display_name': 'Settlement Agreement / Compromise Deed',
        'description': 'Legally binding settlement agreement for dispute resolution',
        'category': 'Legal Agreements',
        'icon': '🤝'
    },
    'power_of_attorney.j2': {
        'display_name': 'Power of Attorney',
        'description': 'Authorization to act on behalf for legal/financial matters',
        'category': 'Legal Agreements',
        'icon': '🔐'
    },
    'contract_agreement.j2': {
        'display_name': 'Contract Agreement',
        'description': 'General contract agreement between parties (requires lawyer review)',
        'category': 'Legal Agreements',
        'icon': '📝'
    },
    'loan_agreement.j2': {
        'display_name': 'Loan Agreement',
        'description': 'Loan agreement with repayment terms (requires lawyer review)',
        'category': 'Legal Agreements',
        'icon': '💰'
    },
    'rent_agreement.j2': {
        'display_name': 'Rental/Lease Agreement',
        'description': 'Rental agreement for property (requires lawyer review)',
        'category': 'Legal Agreements',
        'icon': '🏠'
    },
}

# ============================================================================
# FIELD TYPE INFERENCE
# ============================================================================

def infer_field_metadata(field_name: str) -> t.Dict[str, t.Any]:
    """Infer field type, description, and placeholder from field name."""
    field_lower = field_name.lower()
    
    # Core patterns
    patterns = {
        # Dates
        'date': ('date', 'Date', 'YYYY-MM-DD'),
        'dob': ('date', 'Date of Birth', 'YYYY-MM-DD'),
        
        # Contact
        'email': ('email', 'Email Address', 'example@email.com'),
        'phone': ('tel', 'Phone Number', '+91-XXXXXXXXXX'),
        'mobile': ('tel', 'Mobile Number', '+91-XXXXXXXXXX'),
        'contact': ('tel', 'Contact Number', '+91-XXXXXXXXXX'),
        
        # Numbers
        'age': ('number', 'Age (years)', '30'),
        'amount': ('number', 'Amount (₹)', '10000'),
        'pincode': ('number', 'PIN Code', '110001'),
        'year': ('number', 'Year', '2025'),
        
        # Text fields
        'enrollment_no': ('text', 'Enrollment Number', 'D/12345/2020'),
        'case_number': ('text', 'Case Number', '123/2025'),
        'suit_number': ('text', 'Suit Number', '456/2025'),
        'fir_number': ('text', 'FIR Number', '123/2025'),
        'cheque_number': ('text', 'Cheque Number', '123456'),
        'reference_number': ('text', 'Reference Number', 'REF/2025/001'),
        
        # Large text (textarea)
        'address': ('textarea', 'Full Address', 'Enter complete address...'),
        'facts': ('textarea', 'Facts', 'Enter detailed facts...'),
        'allegations': ('textarea', 'Allegations', 'Enter allegations...'),
        'demands': ('textarea', 'Demands', 'List your demands...'),
        'grounds': ('textarea', 'Grounds', 'State legal grounds...'),
        'prayer': ('textarea', 'Prayer', 'State relief sought...'),
        'objection': ('textarea', 'Objection', 'State objection details...'),
        'reply': ('textarea', 'Reply', 'Enter paragraph reply...'),
        'description': ('textarea', 'Description', 'Enter description...'),
        'details': ('textarea', 'Details', 'Enter details...'),
        
        # Auto-generate
        'summary': ('auto-generate', 'AI Summary (Optional)', 'Leave empty for AI generation'),
    }
    
    # Check exact match
    if field_lower in patterns:
        ftype, desc, placeholder = patterns[field_lower]
        return {'type': ftype, 'description': desc, 'placeholder': placeholder}
    
    # Check partial matches for compound names
    for key, (ftype, desc, placeholder) in patterns.items():
        if key in field_lower:
            return {
                'type': ftype,
                'description': field_name.replace('_', ' ').title(),
                'placeholder': placeholder
            }
    
    # Default fallback
    return {
        'type': 'text',
        'description': field_name.replace('_', ' ').title(),
        'placeholder': f'Enter {field_name.replace("_", " ").lower()}'
    }


def get_template_metadata(template_name: str) -> TemplateInfo:
    """Get metadata for a template."""
    if template_name in TEMPLATE_METADATA:
        meta = TEMPLATE_METADATA[template_name]
        return TemplateInfo(name=template_name, **meta)
    
    # Fallback
    display_name = template_name.replace('.j2', '').replace('_', ' ').title()
    return TemplateInfo(
        name=template_name,
        display_name=display_name,
        description=f'Generate a {display_name.lower()} document',
        category='General',
        icon='📄'
    )

# ============================================================================
# API ENDPOINTS
# ============================================================================

@router.get(
    "/generate-document/templates",
    response_model=TemplateListResponse,
    summary="📋 List All Templates",
    description="Get list of all lawyer-specific legal document templates",
    tags=["Document Generation"]
)
async def list_templates():
    """List all available legal document templates."""
    try:
        templates = get_available_templates()
        
        if not templates:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No templates found"
            )
        
        logger.info(f"📋 Returning {len(templates)} templates")
        
        return TemplateListResponse(
            available_templates=templates,
            total_count=len(templates)
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error listing templates: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not retrieve templates"
        )


@router.get(
    "/generate-document/templates/{template_name}/schema",
    response_model=TemplateSchemaResponse,
    summary="📝 Get Template Schema",
    description="Get field requirements for dynamic form generation",
    tags=["Document Generation"]
)
async def get_template_schema(
    template_name: str = FastAPIPath(..., description="Template filename", examples=["vakalatnama.j2"])
):
    """Get field schema for a template to build dynamic forms."""
    try:
        if not jinja_env:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Document service not configured"
            )
        
        # Get template variables
        variables = get_template_variables(template_name)
        
        if variables is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Template '{template_name}' not found"
            )
        
        # Build field schemas
        fields = []
        supports_ai = False
        
        for var in sorted(variables):
            metadata = infer_field_metadata(var)
            
            field = FieldSchema(
                name=var,
                required=metadata['type'] != 'auto-generate',
                field_type=metadata['type'],
                description=metadata['description'],
                placeholder=metadata['placeholder']
            )
            
            if metadata['type'] == 'auto-generate':
                supports_ai = True
            
            fields.append(field)
        
        logger.info(f"📝 Schema for '{template_name}': {len(fields)} fields")
        
        return TemplateSchemaResponse(
            template_name=template_name,
            required_fields=fields,
            total_fields=len(fields),
            supports_auto_generation=supports_ai
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error getting schema: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not retrieve schema for '{template_name}'"
        )


@router.get(
    "/generate-document/templates/{template_name}/info",
    response_model=TemplateDetailResponse,
    summary="ℹ️ Get Template Details",
    description="Get complete template information including metadata and schema",
    tags=["Document Generation"]
)
async def get_template_info(
    template_name: str = FastAPIPath(..., description="Template filename", examples=["cheque_bounce_notice.j2"])
):
    """Get complete template details (metadata + schema)."""
    try:
        schema = await get_template_schema(template_name)
        info = get_template_metadata(template_name)
        
        return TemplateDetailResponse(
            template_info=info,
            schema=schema
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error getting template info: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not retrieve info for '{template_name}'"
        )


@router.post(
    "/generate-document",
    response_model=DocGenResponse,
    summary="✨ Generate Document",
    description="Generate a legal document from template with AI auto-generation support",
    tags=["Document Generation"]
)
async def generate_doc(request: DocGenRequest):
    """
    Generate a legal document from template.
    
    - Validates template and data
    - Processes AI auto-generation if requested
    - Returns generated document content
    """
    logger.info(f"🔨 Generating '{request.template_name}' with {len(request.data)} fields")
    
    try:
        # Track AI-generated fields
        ai_fields = []
        if request.data.get("summary") in ["auto-generate", "", None]:
            ai_fields.append("summary")
        
        # Generate document
        result = await generate_document(request.template_name, request.data)
        
        # Check for errors
        if result.startswith("Error:"):
            logger.error(f"❌ Generation failed: {result}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=result.replace("Error: ", "")
            )
        
        logger.info(f"✅ Document generated ({len(result)} chars)")
        
        return DocGenResponse(
            document_content=result,
            template_used=request.template_name,
            fields_populated=len(request.data),
            ai_generated_fields=ai_fields
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Generation error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal error during document generation"
        )