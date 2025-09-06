from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field
import typing as t
from pathlib import Path

from services.docgen_service import generate_document
from utils.logger import logger

router = APIRouter()

class DocGenRequest(BaseModel):
    """Defines the structure for a document generation request body."""
    template_name: str = Field(
        ...,
        description="The filename of the Jinja2 template (e.g., 'legal_notice.j2')."
    )
    data: t.Dict[str, t.Any] = Field(
        ...,
        description="A JSON object containing the data to populate the template."
    )

class DocGenResponse(BaseModel):
    """Defines the structure for a document generation response body."""
    document_content: str = Field(..., description="The generated document as a string.")

class TemplateListResponse(BaseModel):
    """Defines the structure for the available templates response."""
    available_templates: list[str] = Field(..., description="A list of available template filenames.")


# API Endpoints 

@router.get(
    "/generate-document/templates",
    response_model=TemplateListResponse,
    tags=["Document Generation"],
    summary="Get the list of available document templates",
    description="Returns a list of all `.j2` template files that can be used for document generation."
)
async def get_available_templates():
    """
    Scans the templates directory and returns a list of available template files.
    A frontend can use this to populate a selection dropdown for the user.
    """
    try:
        template_dir = Path(__file__).parent.parent / "templates"
        templates = [f.name for f in template_dir.glob("*.j2")]
        return TemplateListResponse(available_templates=templates)
    except Exception as e:
        logger.error(f"Could not read the templates directory: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not retrieve the list of document templates."
        )


@router.post(
    "/generate-document",
    response_model=DocGenResponse,
    tags=["Document Generation"],
    summary="Generate a legal document from a template",
    description="Populates a specified Jinja2 template with the provided JSON data to create a document. Use the `/generate-document/templates` endpoint to see available templates."
)
async def handle_document_generation(request: DocGenRequest):
    """
    Handles document generation requests by calling the docgen service.
    """
    logger.info(f"Received request to generate document from template: '{request.template_name}'")
    try:
        generated_doc = await generate_document(request.template_name, request.data)

        if "Error:" in generated_doc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=generated_doc
            )

        return DocGenResponse(document_content=generated_doc)

    except Exception as e:
        logger.error(f"An unexpected error occurred in the docgen endpoint: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred while generating the document."
        )