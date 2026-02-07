from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from typing import Optional

from utils.logger import logger
from utils.storage import upload_to_hf_hub

from services.rag_service import rag_service
from agents.rag_agent import RagAgent
from agents.document_analysis_agent import DocumentAnalysisAgent


router = APIRouter(prefix="/rag-test", tags=["RAG Tester"])

rag_agent = RagAgent()
analysis_agent = DocumentAnalysisAgent()


# ============================================================
# 1️⃣ Upload → Ingest → RAG Query
# ============================================================

@router.post("/upload-and-query")
async def upload_and_query(
    file: UploadFile = File(...),
    query: str = Form(...)
):
    """
    Full pipeline test:
    upload → ingest → RAG query
    """

    try:
        logger.info("TEST: Upload + RAG pipeline started")

        # Upload to HF
        url = await upload_to_hf_hub(file)
        if not url:
            raise HTTPException(500, "Upload failed")

        # Initialize RAG
        if not rag_service.initialized:
            await rag_service.initialize()

        # Ingest document
        document_id = await rag_service.ingest_document(
            url,
            file.filename
        )

        # Run RAG agent
        result = await rag_agent.run(
            query=query,
            document_id=document_id
        )

        return {
            "document_id": document_id,
            "rag_result": result
        }

    except Exception as e:
        logger.error(f"Upload+Query test failed: {e}", exc_info=True)
        raise HTTPException(500, str(e))


# ============================================================
# 2️⃣ Upload → Ingest → Document Analysis
# ============================================================

@router.post("/upload-and-analyze")
async def upload_and_analyze(
    file: UploadFile = File(...)
):
    """
    Full pipeline test:
    upload → ingest → analysis agent
    """

    try:
        logger.info("TEST: Upload + Analysis pipeline started")

        url = await upload_to_hf_hub(file)
        if not url:
            raise HTTPException(500, "Upload failed")

        if not rag_service.initialized:
            await rag_service.initialize()

        document_id = await rag_service.ingest_document(
            url,
            file.filename
        )

        analysis = await analysis_agent.run(document_id)

        return {
            "document_id": document_id,
            "analysis": analysis
        }

    except Exception as e:
        logger.error(f"Upload+Analysis test failed: {e}", exc_info=True)
        raise HTTPException(500, str(e))


# ============================================================
# 3️⃣ Query Existing Document
# ============================================================

@router.post("/query-existing")
async def query_existing(
    document_id: str = Form(...),
    query: str = Form(...)
):
    """
    Query already ingested document
    """

    try:
        result = await rag_agent.run(
            query=query,
            document_id=document_id
        )

        return result

    except Exception as e:
        logger.error(f"Query existing test failed: {e}", exc_info=True)
        raise HTTPException(500, str(e))


# ============================================================
# 4️⃣ Analyze Existing Document
# ============================================================

@router.post("/analyze-existing")
async def analyze_existing(
    document_id: str = Form(...)
):
    """
    Analyze already ingested document
    """

    try:
        analysis = await analysis_agent.run(document_id)
        return {"analysis": analysis}

    except Exception as e:
        logger.error(f"Analysis existing test failed: {e}", exc_info=True)
        raise HTTPException(500, str(e))
